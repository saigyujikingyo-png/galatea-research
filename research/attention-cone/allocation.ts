/** Finite nonverbal alternatives. Attention spends work; only the sensory forecaster updates belief. */
export type Sampling = 'top' | 'quota' | 'iid' | 'residual';
export type Rng = () => number;

export function randomStream(seed: number): Rng {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = Math.imul(state ^ (state >>> 15), 1 | state);
    z ^= z + Math.imul(z ^ (z >>> 7), 61 | z);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

function normalized(weights: readonly number[]): number[] {
  if (!weights.length || weights.some(w => !Number.isFinite(w) || w < 0)) throw Error('invalid distribution');
  const sum = weights.reduce((a, b) => a + b, 0);
  if (!(sum > 0) || !Number.isFinite(sum)) throw Error('no eligible mass');
  return weights.map(w => w / sum);
}

/** Cosine is meaningful here for measured physical directions. Other domains must supply a justified similarity. */
export function coneShares(posterior: readonly number[], cosine: readonly number[] | null, focus: number,
  value: readonly number[] = posterior.map(() => 1)): number[] {
  if (!Number.isFinite(focus) || focus < 0 || focus > 1 || value.length !== posterior.length
    || value.some(v => !Number.isFinite(v) || v < 0)
    || (cosine !== null && (cosine.length !== posterior.length || cosine.some(x => !Number.isFinite(x) || Math.abs(x) > 1)))) {
    throw Error('invalid cone');
  }
  const mass = normalized(posterior).map((p, i) => p * value[i]!);
  if (cosine === null || focus === 0) return normalized(mass);
  const best = Math.max(...cosine.map((x, i) => mass[i]! > 0 ? x : -Infinity));
  if (focus === 1) return normalized(mass.map((w, i) => cosine[i] === best ? w : 0));
  const concentration = focus / (1 - focus);
  return normalized(mass.map((w, i) => w === 0 ? 0 : w * Math.exp(concentration * (cosine[i]! - best))));
}

export function rank(weights: readonly number[], tieStart = 0): number[] {
  const n = weights.length;
  return Array.from({ length: n }, (_, i) => i).sort((a, b) => weights[b]! - weights[a]!
    || (a - tieStart + n) % n - (b - tieStart + n) % n);
}

/** Inverse CDF for a unit draw on already normalized masses. */
export function choose(mass: readonly number[], quantile: number): number {
  if (!(quantile >= 0 && quantile < 1)) throw Error('invalid draw');
  let sum = 0, last = -1;
  for (let i = 0; i < mass.length; i++) {
    if (mass[i]! <= 0) continue;
    last = i; sum += mass[i]!;
    if (quantile < sum) return i;
  }
  if (last < 0) throw Error('empty support');
  return last; // Unit sums can round just below one.
}

export function allocate(mass: readonly number[], budget: number, method: Sampling, rng: Rng, tieStart = 0): number[] {
  const p = normalized(mass);
  if (!Number.isSafeInteger(budget) || budget < 0) throw Error('invalid budget');
  const count = p.map(() => 0);
  if (budget === 0) return count;
  if (method === 'top') { count[rank(p, tieStart)[0]!] = budget; return count; }
  if (method === 'iid') {
    for (let j = 0; j < budget; j++) { const i = choose(p, rng()); count[i] = count[i]! + 1; }
    return count;
  }
  const fractions = p.map((w, i) => { const exact = w * budget; count[i] = Math.floor(exact); return exact - count[i]!; });
  const left = budget - count.reduce((a, b) => a + b, 0);
  if (left === 0) return count;
  if (method === 'quota') {
    for (const i of rank(fractions, tieStart).slice(0, left)) count[i] = count[i]! + 1;
  } else {
    const residual = normalized(fractions);
    for (let j = 0; j < left; j++) {
      const i = choose(residual, (j + rng()) / left); count[i] = count[i]! + 1;
    }
  }
  return count;
}

/** A first visit retains only a numeric state. Revisits can fund private steps up to the decoder's own EOS. */
export function privateBudgets(p: readonly number[], visits: readonly number[], tieStart: number,
  value: readonly number[] = p.map(() => 1)): number[] {
  const budgets = visits.map(() => 0);
  const branches = rank(visits, tieStart).filter(i => visits[i]! >= 2 && p[i]! * value[i]! >= .16).slice(0, 2);
  for (const i of branches) budgets[i] = 4 * (visits[i]! - 1);
  return budgets;
}

export type Proposal = Readonly<{ branch: number; origin: 'rehearsal'; observedAtMs: number }>;
/** Offline nomination of one branch. Repeated internal visits cannot manufacture a fresh matching observation. */
export function propose(p: readonly number[], visits: readonly number[], fresh: Readonly<{ branch: number; atMs: number }> | null,
  tieStart: number, decisionAtMs: number): Proposal | null {
  if (fresh === null || fresh.atMs !== decisionAtMs) return null;
  const [first, second] = rank(p, tieStart);
  if (first === undefined || second === undefined || first !== fresh.branch || visits[first]! < 2
    || p[first]! < .70 || p[first]! - p[second]! < .20) return null;
  return { branch: first, origin: 'rehearsal', observedAtMs: fresh.atMs };
}
