import { isProxy } from 'node:util/types';

/** Dimensionless engineering reserves, not measured energy, feelings or permission.
 * Time and every rate use SECONDS. No clock, sampling, persistence or authority. */
export const BODY_LOAD_LIMITS = Object.freeze({ channels: 16, labelBytes: 128,
  maxRatePerSecond: 1000, maxRecoveryCost: 1000, maxElapsedSeconds: 86_400,
  maxTrials: 8192, maxRootIterations: 64, minTolerance: 1e-10, maxTolerance: 1e-2 });
export type BodyLoadPool = Readonly<{ formationPerSecond: number; recoveryPerSecond: number; recoveryCost: number }>;
export type BodyLoadProfile = Readonly<{ refillPerSecond: number; channels: readonly Readonly<{
  id: string; workCostPerSecond: number; fast: BodyLoadPool; slow: BodyLoadPool;
}>[] }>;
export type BodyLoadState = Readonly<{ atSeconds: number; reserve: number;
  channels: readonly Readonly<{ id: string; fast: number; slow: number }>[] }>;
/** An explicitly held forcing interval. An endpoint observation cannot establish earlier forcing. */
export type BodyLoadDrive = Readonly<{ fromSeconds: number; expiresAtSeconds: number;
  channels: readonly Readonly<{ id: string; load: number }>[] }>;
export type BodyLoadNumerics = Readonly<{ absoluteTolerance: number; maxStepSeconds: number }>;
export type BodyLoadFlux = Readonly<{ refilled: number; workSpent: number; recoverySpent: number;
  channels: readonly Readonly<{ id: string; workSpent: number;
    fast: Readonly<{ formed: number; recovered: number; recoverySpent: number }>;
    slow: Readonly<{ formed: number; recovered: number; recoverySpent: number }>;
  }>[] }>;
type Diagnostics = Readonly<{ trials: number; acceptedSteps: number; implicitSolves: number; rootIterations: number;
  maxEstimatedLocalError: number; errorMeaning: 'STEP_DOUBLING_ESTIMATE_NOT_GLOBAL_ERROR_CERTIFICATE' }>;
export type BodyLoadResult = Readonly<{ semantics: 'ENGINEERING_STATE_NOT_SENSOR_ESTIMATE_OR_PERMISSION'; diagnostics: Diagnostics }> & (
  Readonly<{ status: 'advanced'; state: BodyLoadState; flux: BodyLoadFlux }>
  | Readonly<{ status: 'unavailable'; reason: 'drive-gap' | 'drive-expired' | 'numeric-budget' | 'numeric-resolution' | 'root-limit';
    state: null; flux: null }>
);

function invalid(): never { throw new Error('BODY_LOAD_INVALID'); }
function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const own = Reflect.ownKeys(value);
  if (own.length !== keys.length || own.some(k => typeof k !== 'string' || !keys.includes(k))) invalid();
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) invalid();
    copy[key] = d.value as unknown;
  }
  return copy;
}
function list(value: unknown): unknown[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype
    || value.length < 1 || value.length > BODY_LOAD_LIMITS.channels || Reflect.ownKeys(value).length !== value.length + 1) invalid();
  return Array.from({ length: value.length }, (_, i) => {
    const d = Object.getOwnPropertyDescriptor(value, String(i));
    if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) invalid(); return d.value as unknown;
  });
}
function number(value: unknown, max: number, min = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) invalid();
  return value === 0 ? 0 : value;
}
function label(value: unknown): string {
  if (typeof value !== 'string' || !value.length || value.length > BODY_LOAD_LIMITS.labelBytes
    || /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value) > BODY_LOAD_LIMITS.labelBytes) invalid(); return value;
}
function ordered<T extends { id: string }>(items: T[]): T[] {
  if (new Set(items.map(x => x.id)).size !== items.length) invalid();
  return items.sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}
function pool(value: unknown): BodyLoadPool {
  const r = record(value, ['formationPerSecond', 'recoveryPerSecond', 'recoveryCost']);
  return Object.freeze({ formationPerSecond: number(r.formationPerSecond, BODY_LOAD_LIMITS.maxRatePerSecond),
    recoveryPerSecond: number(r.recoveryPerSecond, BODY_LOAD_LIMITS.maxRatePerSecond),
    recoveryCost: number(r.recoveryCost, BODY_LOAD_LIMITS.maxRecoveryCost) });
}
/** Copy a fixed, explicit parameter declaration. Equal fast/slow rates are permitted for ablation.
 * Parameters and initial reserve/fatigue are not identified from a temperature observation. */
export function validateBodyLoadProfile(value: BodyLoadProfile): BodyLoadProfile {
  const r = record(value, ['refillPerSecond', 'channels']);
  const channels = ordered(list(r.channels).map(value => {
    const c = record(value, ['id', 'workCostPerSecond', 'fast', 'slow']), fast = pool(c.fast), slow = pool(c.slow);
    if (fast.formationPerSecond < slow.formationPerSecond || fast.recoveryPerSecond < slow.recoveryPerSecond) invalid();
    return Object.freeze({ id: label(c.id), workCostPerSecond: number(c.workCostPerSecond, BODY_LOAD_LIMITS.maxRatePerSecond), fast, slow });
  }));
  return Object.freeze({ refillPerSecond: number(r.refillPerSecond, BODY_LOAD_LIMITS.maxRatePerSecond), channels: Object.freeze(channels) });
}
type Vector = { reserve: number; fatigue: number[] };
type Step = { vector: Vector; formed: number[]; recovered: number[]; work: number[]; refilled: number };
class NumericFailure extends Error {
  readonly reason: 'numeric-budget' | 'numeric-resolution' | 'root-limit';
  constructor(reason: NumericFailure['reason']) { super(reason); this.reason = reason; }
}

/** f' = a*u*(1-f) - b*e*f;
 *  e' = rho*(1-e) - e*sum(c*u) - sum(kappa*b*e*f).
 * The cube [0,1]^(2n+1) is invariant. For rho>0, constant u has a unique equilibrium:
 * f*=a*u/(a*u+b*e*) when a*u+b*e*>0. An undriven pool with b=0 retains its initial
 * value, so full-state uniqueness additionally requires a*u+b*e*>0 for every pool.
 * For rho=0 equilibrium may be nonunique: absent load/refill, e-sum(kappa*f) is conserved.
 * In particular e=0 cannot recover fatigue without replenishment. No idle/reset convention
 * silently supplies a healthy initial state.
 *
 * Backward Euler eliminates every f into a strictly increasing scalar equation for e.
 * Its root lies in [0,(oldE+h*rho)/(1+h*(rho+work))]. Conditioning caps h*rate at one;
 * bisection and adaptive step doubling are bounded. The accepted TWO half steps supply
 * BOTH state and flux; the coarse trial and rejected trials contribute no flux.
 * Local estimates are diagnostic, not a rigorous global or physical accuracy certificate.
 */
export function advanceBodyLoad(profileInput: BodyLoadProfile, stateInput: BodyLoadState,
  driveInput: BodyLoadDrive, toSeconds: number, numericsInput: BodyLoadNumerics): BodyLoadResult {
  const profile = validateBodyLoadProfile(profileInput), state = record(stateInput, ['atSeconds', 'reserve', 'channels']);
  const drive = record(driveInput, ['fromSeconds', 'expiresAtSeconds', 'channels']);
  const numerics = record(numericsInput, ['absoluteTolerance', 'maxStepSeconds']);
  const at = number(state.atSeconds, Number.MAX_SAFE_INTEGER), to = number(toSeconds, Number.MAX_SAFE_INTEGER, at);
  const elapsed = number(to - at, BODY_LOAD_LIMITS.maxElapsedSeconds);
  const from = number(drive.fromSeconds, Number.MAX_SAFE_INTEGER), expiry = number(drive.expiresAtSeconds, Number.MAX_SAFE_INTEGER);
  if (expiry <= from) invalid();
  const tolerance = number(numerics.absoluteTolerance, BODY_LOAD_LIMITS.maxTolerance, BODY_LOAD_LIMITS.minTolerance);
  const maxStep = number(numerics.maxStepSeconds, BODY_LOAD_LIMITS.maxElapsedSeconds, Number.MIN_VALUE);
  const states = ordered(list(state.channels).map(value => {
    const r = record(value, ['id', 'fast', 'slow']); return { id: label(r.id), fast: number(r.fast, 1), slow: number(r.slow, 1) };
  }));
  const drives = ordered(list(drive.channels).map(value => {
    const r = record(value, ['id', 'load']); return { id: label(r.id), load: number(r.load, 1) };
  }));
  if (states.length !== profile.channels.length || drives.length !== states.length
    || states.some((s, i) => s.id !== profile.channels[i]!.id || s.id !== drives[i]!.id)) invalid();
  let vector: Vector = { reserve: number(state.reserve, 1), fatigue: states.flatMap(s => [s.fast, s.slow]) };
  const pools = profile.channels.flatMap(c => [c.fast, c.slow]);
  const formation = pools.map((p, j) => p.formationPerSecond * drives[Math.floor(j / 2)]!.load);
  const workRates = profile.channels.map((c, i) => c.workCostPerSecond * drives[i]!.load);
  const workRate = workRates.reduce((sum, x) => sum + x, 0), rho = profile.refillPerSecond;
  const conditioningRate = Math.max(rho + workRate + pools.reduce((sum, p) => sum + p.recoveryCost * p.recoveryPerSecond, 0),
    ...pools.map((p, j) => formation[j]! + p.recoveryPerSecond));
  const stepCap = Math.min(maxStep, conditioningRate === 0 ? maxStep : 1 / conditioningRate);
  let trials = 0, acceptedSteps = 0, implicitSolves = 0, rootIterations = 0, maxEstimatedLocalError = 0;
  const diagnostics = (): Diagnostics => Object.freeze({ trials, acceptedSteps, implicitSolves, rootIterations, maxEstimatedLocalError,
    errorMeaning: 'STEP_DOUBLING_ESTIMATE_NOT_GLOBAL_ERROR_CERTIFICATE' });
  const unavailable = (reason: Extract<BodyLoadResult, { status: 'unavailable' }>['reason']): BodyLoadResult => Object.freeze({
    semantics: 'ENGINEERING_STATE_NOT_SENSOR_ESTIMATE_OR_PERMISSION', status: 'unavailable', reason, state: null, flux: null, diagnostics: diagnostics() });
  if (from > at) return unavailable('drive-gap');
  if (at >= expiry || to >= expiry) return unavailable('drive-expired');
  const solve = (old: Vector, h: number): Step => {
    implicitSolves++;
    const numerator = old.reserve + h * rho, base = 1 + h * (rho + workRate);
    const numerators = old.fatigue.map((f, j) => f + h * formation[j]!);
    const fatigueAt = (e: number) => pools.map((p, j) => numerators[j]! / (1 + h * (formation[j]! + p.recoveryPerSecond * e)));
    const residual = (e: number): number => {
      const f = fatigueAt(e);
      return e * (base + h * pools.reduce((sum, p, j) => sum + p.recoveryCost * p.recoveryPerSecond * f[j]!, 0)) - numerator;
    };
    let lo = 0, hi = numerator / base, e = hi;
    if (numerator !== 0) {
      let converged = false;
      for (let iteration = 0; iteration < BODY_LOAD_LIMITS.maxRootIterations; iteration++) {
        rootIterations++;
        const mid = lo + (hi - lo) / 2;
        if (mid === lo || mid === hi) { converged = true; e = Math.abs(residual(lo)) < Math.abs(residual(hi)) ? lo : hi; break; }
        const f = fatigueAt(mid), total = base + h * pools.reduce((sum, p, j) => sum + p.recoveryCost * p.recoveryPerSecond * f[j]!, 0);
        if (mid * total > numerator) hi = mid; else lo = mid;
        e = lo + (hi - lo) / 2;
      }
      if (!converged) throw new NumericFailure('root-limit');
    }
    const fatigue = fatigueAt(e);
    if (![e, ...fatigue].every(x => Number.isFinite(x) && x >= 0 && x <= 1)) throw new NumericFailure('numeric-resolution');
    return { vector: { reserve: e, fatigue }, formed: fatigue.map((f, j) => h * formation[j]! * (1 - f)),
      recovered: fatigue.map((f, j) => h * pools[j]!.recoveryPerSecond * e * f),
      work: workRates.map(rate => h * rate * e), refilled: h * rho * (1 - e) };
  };
  const formed = pools.map(() => 0), recovered = pools.map(() => 0), work = workRates.map(() => 0);
  let refilled = 0, advanced = 0, step = Math.min(elapsed, stepCap);
  try {
    while (advanced < elapsed) {
      if (trials === BODY_LOAD_LIMITS.maxTrials) throw new NumericFailure('numeric-budget');
      const h = Math.min(step, elapsed - advanced);
      if (!(h > 0) || advanced + h === advanced || h / 2 === 0) throw new NumericFailure('numeric-resolution');
      trials++;
      const coarse = solve(vector, h), first = solve(vector, h / 2), second = solve(first.vector, h / 2);
      const error = Math.max(Math.abs(second.vector.reserve - coarse.vector.reserve),
        ...coarse.vector.fatigue.map((v, j) => Math.abs(second.vector.fatigue[j]! - v)));
      if (error > tolerance) { step = h / 2; continue; }
      vector = second.vector; advanced += h; acceptedSteps += 2;
      maxEstimatedLocalError = Math.max(maxEstimatedLocalError, error);
      for (const accepted of [first, second]) {
        refilled += accepted.refilled;
        for (let j = 0; j < pools.length; j++) { formed[j]! += accepted.formed[j]!; recovered[j]! += accepted.recovered[j]!; }
        for (let i = 0; i < work.length; i++) work[i]! += accepted.work[i]!;
      }
      step = Math.min(stepCap, error < tolerance / 4 ? 2 * h : h);
    }
  } catch (error) { if (error instanceof NumericFailure) return unavailable(error.reason); throw error; }
  const fluxPool = (j: number) => Object.freeze({ formed: formed[j]!, recovered: recovered[j]!, recoverySpent: pools[j]!.recoveryCost * recovered[j]! });
  const fluxChannels = profile.channels.map((c, i) => Object.freeze({ id: c.id, workSpent: work[i]!, fast: fluxPool(2 * i), slow: fluxPool(2 * i + 1) }));
  return Object.freeze({ semantics: 'ENGINEERING_STATE_NOT_SENSOR_ESTIMATE_OR_PERMISSION', status: 'advanced', diagnostics: diagnostics(),
    state: Object.freeze({ atSeconds: to, reserve: vector.reserve, channels: Object.freeze(profile.channels.map((c, i) =>
      Object.freeze({ id: c.id, fast: vector.fatigue[2 * i]!, slow: vector.fatigue[2 * i + 1]! }))) }),
    flux: Object.freeze({ refilled, workSpent: work.reduce((sum, x) => sum + x, 0),
      recoverySpent: fluxChannels.reduce((sum, c) => sum + c.fast.recoverySpent + c.slow.recoverySpent, 0), channels: Object.freeze(fluxChannels) }) });
}
