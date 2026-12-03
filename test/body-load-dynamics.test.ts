import assert from 'node:assert/strict';
import test from 'node:test';
import { advanceBodyLoad, BODY_LOAD_LIMITS, validateBodyLoadProfile } from '../src/body-load-dynamics.ts';
import type { BodyLoadProfile, BodyLoadState, BodyLoadDrive, BodyLoadResult } from '../src/body-load-dynamics.ts';

const p = (formationPerSecond = 0.4, recoveryPerSecond = 0.3, recoveryCost = 0.2) => ({ formationPerSecond, recoveryPerSecond, recoveryCost });
const channel = (id = 'cpu') => ({ id, workCostPerSecond: 0.12, fast: p(), slow: p(0.04, 0.03, 0.4) });
const profile = (ids = ['cpu', 'heat']): BodyLoadProfile => ({ refillPerSecond: 0.08, channels: ids.map(channel) });
const state = (ids = ['cpu', 'heat'], reserve = 0.8, fast = 0.2, slow = 0.3): BodyLoadState =>
  ({ atSeconds: 0, reserve, channels: ids.map(id => ({ id, fast, slow })) });
const drive = (loads = [0.7, 0.3], ids = ['cpu', 'heat']): BodyLoadDrive =>
  ({ fromSeconds: 0, expiresAtSeconds: 100_000, channels: ids.map((id, i) => ({ id, load: loads[i]! })) });
const numerics = { absoluteTolerance: 1e-7, maxStepSeconds: 10 };
function success(result: BodyLoadResult) {
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result)); return result;
}
const near = (actual: number, expected: number, tolerance = 2e-11) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}; tolerance ${tolerance}`);
function balances(initial: BodyLoadState, result: Extract<BodyLoadResult, { status: 'advanced' }>) {
  near(result.state.reserve - initial.reserve, result.flux.refilled - result.flux.workSpent - result.flux.recoverySpent);
  for (const c of result.state.channels) {
    const before = initial.channels.find(x => x.id === c.id)!, flux = result.flux.channels.find(x => x.id === c.id)!;
    for (const pool of ['fast', 'slow'] as const) near(c[pool] - before[pool], flux[pool].formed - flux[pool].recovered);
  }
  near(result.flux.workSpent, result.flux.channels.reduce((sum, c) => sum + c.workSpent, 0));
  near(result.flux.recoverySpent, result.flux.channels.reduce((sum, c) => sum + c.fast.recoverySpent + c.slow.recoverySpent, 0));
}

test('real coupled trajectory balances every channel and reserve using only accepted integration points', () => {
  const initial = state(), parameters = profile(), result = success(advanceBodyLoad(parameters, initial, drive(), 12, numerics));
  assert.ok(result.diagnostics.trials > result.diagnostics.acceptedSteps / 2, 'exercise rejected refinements');
  assert.ok(result.diagnostics.rootIterations > 0);
  assert.ok(result.diagnostics.rootIterations <= result.diagnostics.implicitSolves * BODY_LOAD_LIMITS.maxRootIterations);
  assert.equal(result.diagnostics.implicitSolves, result.diagnostics.trials * 3);
  assert.ok(result.diagnostics.maxEstimatedLocalError <= numerics.absoluteTolerance);
  assert.equal(result.diagnostics.errorMeaning, 'STEP_DOUBLING_ESTIMATE_NOT_GLOBAL_ERROR_CERTIFICATE');
  balances(initial, result);
  for (const [i, c] of result.flux.channels.entries()) for (const k of ['fast', 'slow'] as const)
    near(c[k].recoverySpent, parameters.channels[i]![k].recoveryCost * c[k].recovered);
});

test('zero replenishment cannot recover more fatigue than its finite reserve pays for', () => {
  const parameters: BodyLoadProfile = { refillPerSecond: 0, channels: [{ id: 'cpu', workCostPerSecond: 0,
    fast: p(0, 0.5, 1), slow: p(0, 0.05, 1) }] };
  const initial = state(['cpu'], 0.2, 0.7, 0.5), result = success(advanceBodyLoad(parameters, initial, drive([0], ['cpu']), 100, numerics));
  const end = result.state.channels[0]!;
  near(result.state.reserve - end.fast - end.slow, 0.2 - 0.7 - 0.5);
  assert.ok(end.fast + end.slow >= 1 - 1e-11, 'independent decay to zero would violate this bound');
  assert.ok(result.flux.recoverySpent <= 0.2 + 1e-11);
  assert.ok(result.state.reserve < 1e-4);
  balances(initial, result);
});

test('rho=0 has distinct stationary exhausted states, not a unique healthy idle equilibrium', () => {
  const parameters = { ...profile(['cpu']), refillPerSecond: 0 };
  for (const level of [0.2, 0.8]) {
    const initial = state(['cpu'], 0, level, level), result = success(advanceBodyLoad(parameters, initial, drive([0], ['cpu']), 30, numerics));
    assert.equal(result.state.reserve, 0); assert.equal(result.state.channels[0]!.fast, level);
    assert.equal(result.state.channels[0]!.slow, level); assert.equal(result.flux.recoverySpent, 0);
    balances(initial, result);
  }
});

test('another channel consumes shared reserve and delays this channel recovery; decoupling removes that difference', () => {
  const initial = state(['cpu', 'heat'], 0.7, 0.7, 0.7), parameters = profile();
  const rest = success(advanceBodyLoad(parameters, initial, drive([0, 0]), 8, numerics));
  const busy = success(advanceBodyLoad(parameters, initial, drive([1, 0]), 8, numerics));
  assert.ok(busy.state.reserve < rest.state.reserve - 0.05);
  assert.ok(busy.state.channels[1]!.fast > rest.state.channels[1]!.fast + 0.01);
  const isolated = { ...parameters, channels: parameters.channels.map(c => ({ ...c, workCostPerSecond: 0,
    fast: { ...c.fast, recoveryCost: 0 }, slow: { ...c.slow, recoveryCost: 0 } })) };
  const a = success(advanceBodyLoad(isolated, initial, drive([0, 0]), 8, numerics));
  const b = success(advanceBodyLoad(isolated, initial, drive([1, 0]), 8, numerics));
  near(a.state.channels[1]!.fast, b.state.channels[1]!.fast, 5e-5);
});

test('fixed reserve reduces to independent analytic kinetics and separates fast from slow fatigue', () => {
  const parameters: BodyLoadProfile = { refillPerSecond: 0, channels: [{ id: 'cpu', workCostPerSecond: 0,
    fast: p(0.4, 0.2, 0), slow: p(0.04, 0.02, 0) }] };
  const initial = state(['cpu'], 1, 0, 0), load = 0.8, seconds = 5;
  const result = success(advanceBodyLoad(parameters, initial, drive([load], ['cpu']), seconds, { ...numerics, absoluteTolerance: 1e-8 }));
  near(result.state.reserve, 1);
  for (const k of ['fast', 'slow'] as const) {
    const rates = parameters.channels[0]![k], a = rates.formationPerSecond * load, b = rates.recoveryPerSecond;
    near(result.state.channels[0]![k], a / (a + b) * (1 - Math.exp(-(a + b) * seconds)), 8e-5);
  }
  assert.ok(result.state.channels[0]!.fast > 4 * result.state.channels[0]!.slow);
  balances(initial, result);
});

// Independent explicit RK4 oracle for a short, smooth synthetic ODE trajectory.
function reference(parameters: BodyLoadProfile, initial: BodyLoadState, loads: number[], seconds: number): number[] {
  let y = [initial.reserve, ...initial.channels.flatMap(c => [c.fast, c.slow])];
  const derivative = (x: number[]) => {
    const e = x[0]!, out = [parameters.refillPerSecond * (1 - e)];
    for (const [i, c] of parameters.channels.entries()) {
      out[0]! -= c.workCostPerSecond * loads[i]! * e;
      for (const [k, rates] of [c.fast, c.slow].entries()) {
        const f = x[1 + 2 * i + k]!, recovered = rates.recoveryPerSecond * e * f;
        out.push(rates.formationPerSecond * loads[i]! * (1 - f) - recovered);
        out[0]! -= rates.recoveryCost * recovered;
      }
    }
    return out;
  };
  const steps = 20_000, h = seconds / steps;
  for (let i = 0; i < steps; i++) {
    const a = derivative(y), b = derivative(y.map((v, j) => v + h * a[j]! / 2));
    const c = derivative(y.map((v, j) => v + h * b[j]! / 2)), d = derivative(y.map((v, j) => v + h * c[j]!));
    y = y.map((v, j) => v + h / 6 * (a[j]! + 2 * b[j]! + 2 * c[j]! + d[j]!));
  }
  return y;
}
test('coupled trajectory agrees with a different numerical method; tighter local tolerance reduces actual error', () => {
  const parameters = profile(), initial = state(), expected = reference(parameters, initial, [0.7, 0.3], 20);
  const coarse = success(advanceBodyLoad(parameters, initial, drive(), 20, { ...numerics, absoluteTolerance: 1e-4 }));
  // The tighter 1e-8 request exhausted the fixed trial budget in the first run.
  // Keep the same actual RK4 error gate and budget; request a feasible local estimate.
  const fine = success(advanceBodyLoad(parameters, initial, drive(), 20, { ...numerics, absoluteTolerance: 2e-8 }));
  const error = (s: BodyLoadState) => Math.max(...[s.reserve, ...s.channels.flatMap(c => [c.fast, c.slow])].map((v, j) => Math.abs(v - expected[j]!)));
  assert.ok(error(fine.state) < 1e-4, String(error(fine.state)));
  assert.ok(error(fine.state) < error(coarse.state) / 20);
});

test('constant coupled load approaches its independently solved steady state; same hold partitions converge', () => {
  const parameters = profile(['cpu']), loads = drive([0.6], ['cpu']);
  let low = 0, high = 1;
  const fatigue = (e: number, rates: ReturnType<typeof p>) => rates.formationPerSecond * 0.6 / (rates.formationPerSecond * 0.6 + rates.recoveryPerSecond * e);
  for (let i = 0; i < 100; i++) {
    const e = (low + high) / 2, c = parameters.channels[0]!;
    const residual = parameters.refillPerSecond * (1 - e) - e * c.workCostPerSecond * 0.6
      - [c.fast, c.slow].reduce((sum, r) => sum + r.recoveryCost * r.recoveryPerSecond * e * fatigue(e, r), 0);
    if (residual > 0) low = e; else high = e;
  }
  const equilibrium = (low + high) / 2, result = success(advanceBodyLoad(parameters, state(['cpu'], 1, 0, 0), loads, 800, { ...numerics, absoluteTolerance: 1e-6 }));
  near(result.state.reserve, equilibrium, 2e-5);
  for (const k of ['fast', 'slow'] as const) near(result.state.channels[0]![k], fatigue(equilibrium, parameters.channels[0]![k]), 2e-5);
  const whole = success(advanceBodyLoad(parameters, state(['cpu']), loads, 20, numerics));
  let split = state(['cpu']);
  for (const end of [0.1, 1.3, 4.9, 9, 20]) split = success(advanceBodyLoad(parameters, split, loads, end, numerics)).state;
  near(split.reserve, whole.state.reserve, 8e-5);
  for (const k of ['fast', 'slow'] as const) near(split.channels[0]![k], whole.state.channels[0]![k], 8e-5);
});

test('holding has causal interval and exclusive expiry; zero duration adds no impulse or flux', () => {
  const initial = state(), parameters = profile(), input = drive();
  const zero = success(advanceBodyLoad(parameters, initial, input, 0, numerics));
  assert.deepEqual(zero.state, initial); assert.equal(zero.diagnostics.implicitSolves, 0); balances(initial, zero);
  for (const [modified, target, reason] of [
    [{ ...input, fromSeconds: 1 }, 2, 'drive-gap'], [{ ...input, expiresAtSeconds: 2 }, 2, 'drive-expired'],
  ] as const) {
    const r = advanceBodyLoad(parameters, initial, modified, target, numerics);
    assert.equal(r.status, 'unavailable'); if (r.status !== 'unavailable') throw Error('expected refusal');
    assert.equal(r.reason, reason); assert.equal(r.state, null); assert.equal(r.flux, null); assert.equal(r.diagnostics.implicitSolves, 0);
  }
});

test('frozen trial budget and root limits are bounded; partial internal work never returns a completed state', () => {
  assert.equal(BODY_LOAD_LIMITS.maxTrials, 8192); assert.equal(BODY_LOAD_LIMITS.maxRootIterations, 64);
  const parameters = { refillPerSecond: 0, channels: [{ id: 'cpu', workCostPerSecond: 0, fast: p(0, 0, 0), slow: p(0, 0, 0) }] };
  const initial = state(['cpu']), before = structuredClone(initial);
  const result = advanceBodyLoad(parameters, initial, drive([0], ['cpu']), 1, { absoluteTolerance: 1e-6, maxStepSeconds: 1e-5 });
  assert.equal(result.status, 'unavailable'); if (result.status !== 'unavailable') throw Error('expected budget refusal');
  assert.equal(result.reason, 'numeric-budget'); assert.equal(result.state, null); assert.equal(result.flux, null);
  assert.equal(result.diagnostics.trials, BODY_LOAD_LIMITS.maxTrials);
  assert.equal(result.diagnostics.implicitSolves, 3 * BODY_LOAD_LIMITS.maxTrials);
  assert.ok(result.diagnostics.rootIterations <= 3 * BODY_LOAD_LIMITS.maxTrials * BODY_LOAD_LIMITS.maxRootIterations);
  assert.deepEqual(initial, before);
  const tiny = advanceBodyLoad(parameters, initial, drive([0], ['cpu']), 1, { absoluteTolerance: 1e-6, maxStepSeconds: Number.MIN_VALUE });
  assert.equal(tiny.status === 'unavailable' && tiny.reason, 'numeric-resolution');
});

test('canonical ordering, sixteen channel bound, immutability and smallest positive reserves', () => {
  const parameters = profile(), initial = state(), input = drive();
  const a = success(advanceBodyLoad(parameters, initial, input, 2, numerics));
  const b = success(advanceBodyLoad({ ...parameters, channels: [...parameters.channels].reverse() },
    { ...initial, channels: [...initial.channels].reverse() }, { ...input, channels: [...input.channels].reverse() }, 2, numerics));
  assert.deepEqual(a, b); assert(Object.isFrozen(a.state.channels[0])); assert(Object.isFrozen(a.flux.channels[0]!.fast));
  assert.throws(() => { (a.state as { reserve: number }).reserve = 0; }, TypeError);
  const ids = Array.from({ length: 16 }, (_, i) => String(i));
  assert.equal(success(advanceBodyLoad(profile(ids), state(ids), drive(ids.map(() => 0), ids), 0, numerics)).state.channels.length, 16);
  assert.throws(() => validateBodyLoadProfile(profile([...ids, '17'])), /BODY_LOAD_INVALID/);
  const noCost = { refillPerSecond: 0, channels: [{ id: 'cpu', workCostPerSecond: 0, fast: p(0, 0, 0), slow: p(0, 0, 0) }] };
  const tiny = success(advanceBodyLoad(noCost, state(['cpu'], Number.MIN_VALUE, 0, 0), drive([0], ['cpu']), 1, numerics));
  assert.equal(tiny.state.reserve, Number.MIN_VALUE);
});

test('invalid declarations refuse without invoking accessors/proxy traps or mutating inputs', () => {
  const initial = state(), parameters = profile(), input = drive();
  for (const invalid of [NaN, Infinity, -1, 1.1]) assert.throws(() => advanceBodyLoad(parameters, { ...initial, reserve: invalid }, input, 1, numerics), /BODY_LOAD_INVALID/);
  assert.throws(() => advanceBodyLoad(parameters, initial, input, -1, numerics), /BODY_LOAD_INVALID/);
  assert.throws(() => advanceBodyLoad(parameters, initial, input, BODY_LOAD_LIMITS.maxElapsedSeconds + 1, numerics), /BODY_LOAD_INVALID/);
  assert.throws(() => advanceBodyLoad(parameters, initial, { ...input, channels: [input.channels[0]!] }, 1, numerics), /BODY_LOAD_INVALID/);
  assert.throws(() => validateBodyLoadProfile({ ...parameters, refillPerSecond: 1001 }), /BODY_LOAD_INVALID/);
  assert.throws(() => validateBodyLoadProfile({ ...parameters, channels: [channel(), channel()] }), /BODY_LOAD_INVALID/);
  assert.throws(() => validateBodyLoadProfile({ ...parameters, channels: [{ ...channel(), fast: p(0, 0), slow: p() }] }), /BODY_LOAD_INVALID/);
  const getter = Object.defineProperty({ ...initial }, 'reserve', { get: () => assert.fail('getter ran') });
  assert.throws(() => advanceBodyLoad(parameters, getter, input, 1, numerics), /BODY_LOAD_INVALID/);
  const proxy = new Proxy(initial, { ownKeys: () => assert.fail('proxy trap ran') });
  assert.throws(() => advanceBodyLoad(parameters, proxy, input, 1, numerics), /BODY_LOAD_INVALID/);
});
