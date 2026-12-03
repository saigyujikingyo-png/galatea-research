/** Six measured owner signals: engagement, arousal, fatigue, interruption cost, exploration and resource headroom. */
export type InternalState = readonly [number, number, number, number, number, number];
export type Triple = readonly [number, number, number];
export type Regulator = Readonly<{
  version: 1; base: Triple; success?: Triple; afterPositive?: Triple; hidden: readonly number[]; output: readonly number[];
}>;
export type Controls = Readonly<{ pull: number; frequency: number; diffusion: number }>;
export const residualScale = .75;
export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

export function readRegulator(value: unknown): Regulator {
  if (!value || typeof value !== 'object') throw Error('missing regulator');
  const v = value as Partial<Regulator>;
  function vector(a: unknown, n: number, limit: number): readonly number[] {
    if (!Array.isArray(a) || a.length !== n || Array.from(a).some(x => !Number.isFinite(x) || Math.abs(x) > limit))
      throw Error('invalid regulator weights');
    return Object.freeze([...a]);
  }
  if (v.version !== 1) throw Error('unsupported regulator version');
  const success = v.success === undefined ? undefined : vector(v.success,3,1) as Triple;
  const afterPositive = v.afterPositive === undefined ? undefined : vector(v.afterPositive,3,1) as Triple;
  if (success?.some(x=>x<0) || afterPositive?.some(x=>x<0) || (afterPositive && !success)) throw Error('invalid probability');
  return Object.freeze({version: 1, base: vector(v.base, 3, 1) as Triple, ...(success ? {success} : {}), ...(afterPositive ? {afterPositive} : {}),
    hidden: vector(v.hidden, 8 * 7, 20), output: vector(v.output, 3 * 9, 20)});
}

/** The last entry of each row is its bias. All three residuals are initially permitted to be zero. */
export function layer(x: readonly number[], weights: readonly number[], units: number): number[] {
  const stride = x.length + 1;
  return Array.from({length: units}, (_, i) => {
    let z = weights[i * stride + x.length]!;
    for (let j = 0; j < x.length; j++) z += weights[i * stride + j]! * x[j]!;
    return Math.tanh(z);
  });
}

export function regulate(net: Regulator, state: InternalState | null, mode: 'fixed'|'learned'): Controls {
  let u: readonly number[] = net.base;
  if (state !== null && (state.length !== 6 || Array.from(state).some(x => !Number.isFinite(x) || x < 0 || x > 1)))
    throw Error('invalid internal state');
  if (mode === 'learned' && state !== null) {
    const h = layer(state.map(x => 2*x-1), net.hidden, 8);
    u = layer(h, net.output, 3).map((delta, i) => clamp(net.base[i]! + residualScale * delta, -1, 1));
  }
  return {pull: 1.55 + 1.25*u[0]!, frequency: 3 + 2.35*u[1]!, diffusion: .36 + .31*u[2]!};
}
