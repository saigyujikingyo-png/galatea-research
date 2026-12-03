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
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { publish } from './retrieval-fixtures.ts';

// Synthetic, untrained weights. CPU backward checks take no optimizer steps.
const FORMAT = 'affect-equilibrium-gru-v1', TOLERANCE = 2e-6;
type Tensor = 'ih' | 'hh' | 'bi' | 'bh' | 'tau' | 'out' | 'bo' | 'weight_mu' | 'state_mu' | 'bias_mu';
function fixture(hidden = 8, equilibrium = true) {
  const lengths: Record<Tensor, number> = { ih: 3 * hidden * 48, hh: 3 * hidden * hidden,
    bi: 3 * hidden, bh: 3 * hidden, tau: hidden, out: 16 * hidden, bo: 16,
    weight_mu: equilibrium ? hidden * 48 : 0, state_mu: equilibrium ? hidden : 0, bias_mu: equilibrium ? hidden : 0 };
  const offsets = {} as Record<Tensor, number>; let count = 0;
  for (const name of Object.keys(lengths) as Tensor[]) { offsets[name] = count; count += lengths[name]; }
  const bytes = new Uint8Array(4 * count), view = new DataView(bytes.buffer);
  const put = (name: Tensor, index: number, value: number) => {
    assert(index >= 0 && index < lengths[name]); view.setFloat32(4 * (offsets[name] + index), value, true);
  };
  for (let i = 0; i < hidden; i++) put('tau', i, 1000 + i * 1000);
  const signed = () => {
    const digest = createHash('sha256').update(bytes).digest('hex');
    return { digest, manifest: { format: equilibrium ? FORMAT : 'affect-leaky-gru-v1',
      featureSchema: 'affect-feature16-v1', hiddenSize: hidden, weightsSha256: digest } };
  };
  const load = () => { const { manifest, digest } = signed(); return loadAffectWeights(manifest, bytes, digest); };
  return { hidden, bytes, lengths, offsets, put, signed, load };
}
const frame = (overrides: Partial<AffectFrame> = {}): AffectFrame => ({ values: Array<number>(16).fill(0),
  mask: Array<boolean>(16).fill(false), agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true, ...overrides });
const observed = (value: number, overrides: Partial<AffectFrame> = {}) => {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[0] = value; mask[0] = true; return frame({ values, mask, ...overrides });
};
function predictions(result: AffectResult): readonly number[] {
  assert.equal(result.status, 'available'); if (result.status !== 'available') assert.fail(); return result.predictions;
}
const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
const near = (actual: number, expected: number, tolerance = TOLERANCE) =>
  assert(Math.abs(actual - expected) <= tolerance, `${actual} versus ${expected}, tolerance ${tolerance}`);
function drive() {
  const f = fixture();
  f.put('bi', f.hidden, 100); // z=1: no event jump, so timing can be tested independently of the GRU.
  f.put('weight_mu', 0, 2); f.put('bias_mu', 0, -1); f.put('out', 0, 1);
  return f;
}

test('new format has exactly three additional tensors and strict length/digest/schema binding', () => {
  for (const h of [8, 576]) {
    const f = fixture(h), count = 3 * h * h + 217 * h + 16, info = inspectAffectWeights(f.load());
    assert.equal(info.parameterCount, count); assert.equal(f.bytes.length, count * 4);
    assert.equal(h === 576 ? count : 0, h === 576 ? 1_120_336 : 0);
    assert.equal(info.featureSchema, 'affect-feature16-v1'); assert(Object.isFrozen(info));
    const { manifest, digest } = f.signed();
    for (const bad of [{ ...manifest, format: 'affect-leaky-gru-v1' }, { ...manifest, featureSchema: 'other' },
      { ...manifest, state: [] }, { ...manifest, hiddenSize: 7 }, { ...manifest, weightsSha256: '0'.repeat(64) }])
      assert.throws(() => loadAffectWeights(bad, f.bytes, digest));
    assert.throws(() => loadAffectWeights(manifest, f.bytes.subarray(0, f.bytes.length - 4), digest));
  }
  for (const tensor of ['weight_mu', 'state_mu', 'bias_mu'] as const) for (const value of [NaN, Infinity, -Infinity]) {
    const f = fixture(); f.put(tensor, 0, value); assert.throws(() => f.load());
  }
  const f = fixture(), { manifest, digest } = f.signed(); let called = 0;
  const getter = Object.defineProperty({ ...manifest }, 'format', { get() { called++; return FORMAT; } });
  assert.throws(() => loadAffectWeights(getter, f.bytes, digest)); assert.equal(called, 0);
});

test('known held high/low inputs converge to distinct nonzero equilibria and byte aliases cannot replace targets', () => {
  const f = drive(), weights = f.load(); f.bytes.fill(0);
  for (const value of [0, 1]) {
    const network = createAffectNetwork(weights);
    near(predictions(network.step(observed(value)))[0]!, .5);
    const result = predictions(network.step(frame({ event: false, elapsedMs: 60_000 })));
    near(result[0]!, sigmoid(Math.fround(Math.tanh(2 * value - 1))), 1e-7);
    assert.notEqual(result[0], .5);
  }
});

test('quiet ignores current input and age numerically; full elapsed is never clipped to one hour', () => {
  const f = drive(); f.put('tau', 0, 3_600_000); const weights = f.load();
  const a = createAffectNetwork(weights), b = createAffectNetwork(weights);
  a.step(observed(1)); b.step(observed(1));
  const elapsedMs = 7_200_000, ar = predictions(a.step(frame({ event: false, elapsedMs })));
  const br = predictions(b.step(observed(0, { event: false, elapsedMs, agesMs: Array<number>(16).fill(7_200_000) })));
  assert.deepEqual(ar, br);
  const mu = Math.fround(Math.tanh(1));
  near(ar[0]!, sigmoid(Math.fround(mu * (1 - Math.exp(-2)))), 1e-7);
  assert(Math.abs(ar[0]! - sigmoid(mu * (1 - Math.exp(-1)))) > .01);
});

test('quiet partitioning preserves endpoint within tolerance and never performs an extra event', () => {
  const weights = drive().load(), whole = createAffectNetwork(weights), split = createAffectNetwork(weights);
  whole.step(observed(1)); split.step(observed(1));
  const target = predictions(whole.step(frame({ event: false, elapsedMs: 10_000 })));
  let actual: readonly number[] = [];
  for (let i = 0; i < 100; i++) actual = predictions(split.step(observed(i % 2, { event: false, elapsedMs: 100 })));
  actual.forEach((value, i) => near(value, target[i]!));
  const eventA = predictions(whole.step(observed(0, { elapsedMs: 1000 })));
  const eventB = predictions(split.step(observed(0, { elapsedMs: 1000 })));
  eventA.forEach((value, i) => near(value, eventB[i]!));
});

test('right-endpoint switch cannot apply the new equilibrium to the already elapsed interval', () => {
  const network = createAffectNetwork(drive().load()), low = Math.fround(Math.tanh(-1)), high = -low;
  network.step(observed(0));
  const before = Math.fround(low * (1 - Math.exp(-2)));
  const switched = predictions(network.step(observed(1, { elapsedMs: 2000 })));
  near(switched[0]!, sigmoid(before), 1e-7); assert(switched[0]! < .5);
  near(predictions(network.step(frame({ event: false, elapsedMs: 1000 })))[0]!,
    sigmoid(Math.fround(high + (before - high) * Math.exp(-1))), 1e-7);
});

test('new target and event GRU read the same pre-event state, not each other\'s updated result', () => {
  const f = fixture(); f.put('bi', 2 * f.hidden, .7); f.put('state_mu', 0, 1); f.put('out', 0, 1);
  const network = createAffectNetwork(f.load());
  assert(predictions(network.step(frame()))[0]! > .55);
  // Pre-event h was zero: mu must be zero even though this event changed h.
  near(predictions(network.step(frame({ event: false, elapsedMs: 60_000 })))[0]!, .5, 1e-7);
});

test('unknown mask is distinct from observed zero; invalid/reset/close clear both latent vectors', () => {
  const f = drive(); f.put('weight_mu', 0, 0); f.put('weight_mu', 16, 1); f.put('bias_mu', 0, -.5);
  const weights = f.load(), known = createAffectNetwork(weights), unknown = createAffectNetwork(weights);
  known.step(observed(0)); unknown.step(frame());
  const quiet = frame({ event: false, elapsedMs: 60_000 });
  assert(predictions(known.step(quiet))[0]! > .6); assert(predictions(unknown.step(quiet))[0]! < .4);
  const values = Array<number>(16).fill(0); values[0] = 1;
  assert.deepEqual(known.step(frame({ values })), { status: 'unavailable', reason: 'invalid-frame' });
  assert.deepEqual(known.step(quiet), { status: 'unavailable', reason: 'faulted' });
  known.reset(); near(predictions(known.step(quiet))[0]!, .5);
  unknown.reset(); near(predictions(unknown.step(quiet))[0]!, .5);
  known.step(observed(0)); known.close(); known.reset();
  assert.deepEqual(known.step(quiet), { status: 'unavailable', reason: 'closed' });
});

test('numeric failure clears an already held target and latches until explicit reset', t => {
  const network = createAffectNetwork(drive().load());
  network.step(observed(1));
  assert(predictions(network.step(frame({ event: false, elapsedMs: 1000 })))[0]! > .6);
  const broken = t.mock.method(Math, 'exp', () => NaN);
  try { assert.deepEqual(network.step(frame({ event: false, elapsedMs: 1000 })),
    { status: 'unavailable', reason: 'numeric-fault' }); } finally { broken.mock.restore(); }
  assert.deepEqual(network.step(frame()), { status: 'unavailable', reason: 'faulted' });
  network.reset(); near(predictions(network.step(frame({ event: false, elapsedMs: 60_000 })))[0]!, .5, 1e-7);
});

function dense(hidden: number, equilibrium = true) {
  const f = fixture(hidden, equilibrium);
  (Object.keys(f.lengths) as Tensor[]).forEach((name, group) => {
    if (name !== 'tau') for (let i = 0; i < f.lengths[name]; i++)
      f.put(name, i, ((13 * i + 7 * group) % 29 - 14) / (64 * Math.sqrt(hidden)));
  });
  return f;
}
function varied(index: number): AffectFrame {
  const mask = Array.from({ length: 16 }, (_, i) => (index + i) % 4 !== 0);
  return frame({ mask, values: mask.map((present, i) => !present ? 0 : i === 5 || i === 11
    ? ((i + index) % 9 - 4) / 4 : ((i + 3 * index) % 9) / 8),
  agesMs: Array.from({ length: 16 }, (_, i) => [0, 37, 999, 60_000, 3_600_000, 7_200_000][(i + index) % 6]!),
  elapsedMs: [0, 137, 2000, 19, 891][index % 5]!, event: index % 3 !== 2 });
}

test('zero-target new model reproduces the old format within tolerance, with the old byte contract intact', () => {
  const old = dense(8, false), current = fixture(8);
  current.bytes.set(old.bytes);
  const legacy = createAffectNetwork(old.load()), zeroTarget = createAffectNetwork(current.load());
  assert.equal(inspectAffectWeights(old.load()).parameterCount, 1544);
  for (let i = 0; i < 40; i++) {
    const input = varied(i), expected = predictions(legacy.step(input)), actual = predictions(zeroTarget.step(input));
    actual.forEach((value, j) => near(value, expected[j]!));
  }
});

test('original source expiry clears the held target; reset and a different source cannot revive it', t => {
  const directory = mkdtempSync(join(tmpdir(), 'affect-equilibrium-source-'));
  assert(!directory.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), keys = generateKeySet();
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys, schemaVersion: 2 }, 4,
  { clock: { wall: wall.sample, monotonic: mono.read } });
  const identity = { tenantId: 'synthetic-equilibrium', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
  const store = vault.store, scope = store.ensureScope(identity);
  const refs = ['first', 'second'].map(key => {
    const event = store.acceptEvent(scope, { source: 'synthetic-equilibrium', eventKey: key,
      evidence: { speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: key, occurredAt: null } });
    return publish(store, scope, [event]);
  });
  const f = drive(); f.put('weight_mu', 0, 0); f.put('weight_mu', 9, 2);
  const host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity, refs,
    weights: f.load(), expectedSha256: f.signed().digest, clock: mono.sample, clockDomain: 'synthetic-monotonic', maxFeatureAgeMs: 200 });
  t.after(() => { host.close(); vault.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  const input = (index: number, value: number, observedAtWallMs: number) => {
    const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false); values[9] = value; mask[9] = true;
    return { schema: 'affect-feature16-v1' as const, channel: 'context' as const, origin: 'external' as const,
      private: false, refs: [refs[index]!], observedAtWallMs, values, mask };
  };
  assert.equal(host.ingest(input(0, 1, 100_000)).status, 'accepted');
  wall.advanceTo(100_100); mono.advanceTo(1100);
  assert(host.tick().predictions![0]! > .51);
  wall.advanceTo(100_200); mono.advanceTo(1200);
  const expired = host.tick(); assert.equal(expired.reason, 'feature-expired'); assert.equal(expired.predictions, null);
  assert.equal(host.reset().predictions, null);
  assert.equal(host.ingest(input(1, .5, 100_200)).status, 'unavailable');
  wall.advanceTo(100_300); mono.advanceTo(1300);
  assert.equal(host.tick().predictions, null);
});

const pythonBridge = String.raw`
import json, math, pathlib, sys
request = json.loads(sys.stdin.buffer.read().decode('utf-8'))
sys.path.insert(0, sys.argv[1])
import torch
from model import EquilibriumGRU, EquilibriumState, LeakyGRU, snapshot, install, export_model, load_model
from protocol import EQUILIBRIUM_TENSOR_ORDER, TENSOR_ORDER
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(20261105)
def encoded(f):
    return torch.tensor([[*f['values'], *[float(v) for v in f['mask']],
        *[min(1, math.log1p(v) / math.log1p(3600000)) for v in f['agesMs']]]], dtype=torch.float32)
def sequence(model):
    state, out = model.initial(1), []
    with torch.no_grad():
        for item in request['frames']:
            if item['reset']: state = model.initial(1)
            f = item['frame']
            y, state = model.step(encoded(f), state, torch.tensor([f['elapsedMs']], dtype=torch.float32), event=f['event'])
            out.append(y[0].tolist())
    return out
cases = []
for size, new in [(8,True),(576,True),(8,False)]:
    model = EquilibriumGRU(size) if new else LeakyGRU(size)
    tensors = snapshot(model)
    for group, (name, value) in enumerate(tensors.items()):
        if name == 'tau_ms':
            tensors[name] = 1000 * (1 + torch.arange(size, dtype=torch.float32) % 17)
        else:
            tensors[name] = ((torch.arange(value.numel(), dtype=torch.float32).reshape(value.shape)*13 + group*7)%29-14)/(64*math.sqrt(size))
    install(model, tensors)
    directory = str(pathlib.Path(request['directory']) / (('new-' if new else 'legacy-')+str(size)))
    manifest = export_model(directory, model, snapshot(model))
    loaded, again = load_model(directory, manifest['weightsSha256'])
    assert again == manifest and (isinstance(loaded, EquilibriumGRU) == new)
    expected = sequence(model)
    assert sequence(loaded) == expected
    cases.append({'directory':directory, 'predictions':expected})
# TS-created bytes must also pass the public Python loader with the same results.
loaded, _ = load_model(request['typescriptDirectory'], request['typescriptSha256'])
cases.append({'directory':request['typescriptDirectory'], 'predictions':sequence(loaded)})
# Exercise resets with a genuinely nonzero held target from the exported model.
rx, rdt = torch.ones((2,48)), torch.full((2,), 1000.)
_, rich = loaded.step(rx, loaded.initial(2), rdt)
assert torch.count_nonzero(rich.mu) > 0
copied_rich = rich.clone(); copied_rich.mu.add_(.25)
assert not torch.equal(copied_rich.mu, rich.mu)
masked_rich = rich.reset(torch.tensor([True,False]))
assert torch.count_nonzero(masked_rich.h[0]) == 0 and torch.count_nonzero(masked_rich.mu[0]) == 0
assert torch.equal(masked_rich.h[1],rich.h[1]) and torch.equal(masked_rich.mu[1],rich.mu[1])
assert torch.count_nonzero(rich.reset().h) == 0 and torch.count_nonzero(rich.reset().mu) == 0
ry0, rs0 = loaded.step(rx, rich, rdt, reset=True)
ry1, rs1 = loaded.step(rx, loaded.initial(2), rdt)
assert torch.equal(ry0,ry1) and torch.equal(rs0.h,rs1.h) and torch.equal(rs0.mu,rs1.mu)
# State clones and batched resets include mu, preserve untouched rows and autograd.
model = EquilibriumGRU(8)
assert tuple(model.export_tensors()) == EQUILIBRIUM_TENSOR_ORDER
assert all(torch.count_nonzero(getattr(model,n)) == 0 for n in EQUILIBRIUM_TENSOR_ORDER[-3:])
x = torch.ones((2,48)); dt = torch.full((2,), 1000.)
state = model.initial(2)
_, state = model.step(x, state, dt)
_, state = model.step(x, state, dt)
copied = state.clone()
assert copied.h.data_ptr() != state.h.data_ptr() and copied.mu.data_ptr() != state.mu.data_ptr()
assert copied.h.requires_grad and copied.mu.requires_grad
reset = state.reset(torch.tensor([True,False]))
assert torch.count_nonzero(reset.h[0]) == 0 and torch.count_nonzero(reset.mu[0]) == 0
assert torch.equal(reset.h[1], state.h[1]) and torch.equal(reset.mu[1], state.mu[1])
y, next_state = model.step(x, state, dt, event=False)
y.sum().backward()
gradients = {name:float(getattr(model,name).grad.abs().sum()) for name in EQUILIBRIUM_TENSOR_ORDER[-3:]}
gradients['log_tau_offset'] = float(model.log_tau_offset.grad.abs().sum())
assert all(math.isfinite(v) and v > 0 for v in gradients.values())
assert all(torch.count_nonzero(getattr(model,n)) == 0 for n in EQUILIBRIUM_TENSOR_ORDER[-3:]), 'NO_OPTIMIZER_UPDATES'
empty = state.reset()
assert torch.count_nonzero(empty.h) == 0 and torch.count_nonzero(empty.mu) == 0
y0, s0 = model.step(x, state, dt, reset=True)
y1, s1 = model.step(x, model.initial(2), dt)
assert torch.equal(y0,y1) and torch.equal(s0.h,s1.h) and torch.equal(s0.mu,s1.mu)
_, s2 = model.step(x*0, state, dt, event=False)
_, s3 = model.step(x, state, dt, event=False)
assert torch.equal(s2.h,s3.h) and torch.equal(s2.mu,s3.mu)
refusals = []
for bad_x, bad_s, bad_dt in [(x.double(),state,dt), (x,state,torch.tensor([-1.,0.])),
    (x,EquilibriumState(state.h,state.mu[:1]),dt), (x*float('nan'),state,dt)]:
    try: model.step(bad_x,bad_s,bad_dt)
    except ValueError: refusals.append(True)
    else: raise AssertionError('INVALID_TENSOR_ACCEPTED')
assert not torch.cuda.is_initialized()
print(json.dumps({'cases':cases, 'gradients':gradients, 'refusals':len(refusals), 'optimizerSteps':0,
    'torch':torch.__version__, 'device':'cpu', 'cudaInitialized':False},allow_nan=False))
`;

test('actual CPU PyTorch export/load matches TS H8/H576 and validates complete state/autograd without training', t => {
  const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const directory = mkdtempSync(join(tmpdir(), 'affect-equilibrium-'));
  const rel = relative(root, realpathSync(directory));
  assert(isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep), 'runtime artifacts must stay outside source tree');
  const temporary = join(directory, 'tmp'); mkdirSync(temporary);
  const typescriptDirectory = join(directory, 'typescript-artifact'); mkdirSync(typescriptDirectory);
  const f = dense(8), signed = f.signed();
  writeFileSync(join(typescriptDirectory, 'manifest.json'), JSON.stringify(signed.manifest));
  writeFileSync(join(typescriptDirectory, 'weights.f32le'), f.bytes);
  const frames = Array.from({ length: 30 }, (_, i) => ({ frame: varied(i), reset: i === 19 }));
  frames.push({ frame: frame({ event: false, elapsedMs: 7_200_000 }), reset: false });
  frames.push({ frame: frame({ event: false, elapsedMs: Number.MAX_SAFE_INTEGER }), reset: false });
  const request = { directory, typescriptDirectory, typescriptSha256: signed.digest, frames };
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_CPU_ONLY_NO_OPTIMIZER',
    tolerance: TOLERANCE, frames, temporary }));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const result = spawnSync(process.env.AFFECT_EQUILIBRIUM_PYTHON ?? 'python',
    ['-X', 'utf8', '-I', '-B', '-c', pythonBridge, join(root, 'research/affect-core')], {
      input: JSON.stringify(request), encoding: 'utf8', cwd: directory,
      env: { ...process.env, TEMP: temporary, TMP: temporary, TMPDIR: temporary,
        CUDA_VISIBLE_DEVICES: '-1', OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
      timeout: 60_000, maxBuffer: 4 * 1024 * 1024,
    });
  writeFileSync(join(directory, 'python.stdout.log'), result.stdout ?? '');
  writeFileSync(join(directory, 'python.stderr.log'), result.stderr ?? '');
  assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
  const reference = JSON.parse(result.stdout) as { cases: Array<{ directory: string; predictions: number[][] }>;
    gradients: Record<string, number>; refusals: number; optimizerSteps: number; torch: string; device: string; cudaInitialized: boolean };
  assert.equal(reference.optimizerSteps, 0); assert.equal(reference.cudaInitialized, false); assert.equal(reference.device, 'cpu');
  assert.equal(reference.refusals, 4); assert(Object.values(reference.gradients).every(value => value > 0 && Number.isFinite(value)));
  let maxAbs = 0;
  for (const item of reference.cases) {
    const manifest = JSON.parse(readFileSync(join(item.directory, 'manifest.json'), 'utf8')) as { weightsSha256: string };
    const network = createAffectNetwork(loadAffectWeights(manifest, readFileSync(join(item.directory, 'weights.f32le')), manifest.weightsSha256));
    frames.forEach((input, i) => {
      if (input.reset) network.reset();
      const actual = predictions(network.step(input.frame));
      actual.forEach((value, j) => { const difference = Math.abs(value - item.predictions[i]![j]!);
        maxAbs = Math.max(maxAbs, difference); near(value, item.predictions[i]![j]!); });
    });
    network.close();
  }
  t.diagnostic(JSON.stringify({ maxAbs, tolerance: TOLERANCE, torch: reference.torch, gradients: reference.gradients,
    optimizerSteps: 0, device: 'cpu', comparedScalars: reference.cases.length * frames.length * 16 }));
});
