/** Can a held-out, independently sourced direction improve the allocation? */
import { allocate, coneShares, randomStream, rank } from './allocation.ts';
import type { Rng } from './allocation.ts';

const sources = ['independent', 'copied', 'unrelated'] as const;
type Source = typeof sources[number];
type Condition = Source | 'shifted';
type Observation = Readonly<{ first: number; axis: number; source: Source }>;
type Trial = Readonly<{ input: Observation; truth: number | null }>;
const n = 8, ids = Array.from({ length: n }, (_, i) => i);
const seeds = [103, 211, 317, 431, 541, 653, 769, 887];
const mixGrid = [0, .25, .5, .75, 1];

function cue(truth: number | null, reliability: number, rng: Rng): number {
  if (truth === null) return Math.floor(rng() * n);
  return rng() < reliability ? truth : (truth + 1 + Math.floor(rng() * (n - 1))) % n;
}
function bank(condition: Condition, count: number, seed: number): Trial[] {
  const rng = randomStream(seed);
  return Array.from({ length: count }, () => {
    const truth = rng() < .125 ? null : Math.floor(n * rng());
    const first = cue(truth, .55, rng);
    const axis = condition === 'copied' ? first
      : condition === 'independent' ? cue(truth, .85, rng) : Math.floor(n * rng());
    return { input: { first, axis, source: condition === 'shifted' ? 'independent' : condition }, truth };
  });
}
function initial(first: number) { return ids.map(i => i === first ? .55 : .45 / (n - 1)); }
function mixture(input: Observation, lambda: number, axis = input.axis) {
  const prior = initial(input.first);
  if (lambda === 0) return prior;
  const directional = coneShares(prior, ids.map(i => Math.cos(2 * Math.PI * (i-axis) / n)), .75);
  return prior.map((p, i) => (1 - lambda) * p + lambda * directional[i]!);
}
function declaredBayes(input: Observation) {
  const prior = initial(input.first);
  if (input.source !== 'independent') return prior;
  const mass = prior.map((p, i) => p * (input.axis === i ? .85 : .15 / (n - 1)));
  const sum = mass.reduce((a, b) => a+b);
  return mass.map(x => x / sum);
}
function brier(distribution: readonly number[], label: number): number {
  return distribution.reduce((sum, p, i) => sum + (p - Number(i === label)) ** 2, 0);
}
function fit(calibration: readonly Trial[]) {
  const matched = calibration.filter(t => t.truth !== null);
  const losses = mixGrid.map(lambda => matched.reduce((sum,t) => sum + brier(mixture(t.input,lambda),t.truth!),0) / matched.length);
  const best = losses.indexOf(Math.min(...losses));
  return { lambda: mixGrid[best]!, losses, labelled: matched.length };
}
const calibration = Object.fromEntries(
  sources.map((source, i) => [source, fit(bank(source, 384, 994501 + i * 1297))]),
) as Record<Source, ReturnType<typeof fit>>;
const arms = ['posterior_only','full_cone','calibrated','shuffled','declared_bayes'] as const;
const conditions: Condition[] = [...sources,'shifted'];
const holdout = conditions.map((condition, group) => {
  const trials = bank(condition, 320, 3007013 + group*4099);
  const matched = trials.filter(t => t.truth !== null).length;
  const results = arms.map(arm => {
    let loss=0, top=0, usefulMass=0;
    const coverage=seeds.map(()=>0), usefulVisits=seeds.map(()=>0);
    for (const [i, t] of trials.entries()) {
      const lambda = calibration[t.input.source].lambda;
      const otherAxis = trials[(i+43)%trials.length]!.input.axis;
      const p = arm === 'declared_bayes' ? declaredBayes(t.input)
        : mixture(t.input, arm === 'posterior_only' ? 0 : arm === 'full_cone' ? 1 : lambda,
          arm === 'shuffled' ? otherAxis : t.input.axis);
      const visits = seeds.map(seed => allocate(p,12,'residual',randomStream(seed*4099 + group*769 + i*337),i%n));
      if (t.truth === null) continue;
      loss += brier(p,t.truth); top += Number(rank(p,i%n)[0] === t.truth); usefulMass += p[t.truth]!;
      for(const [j, v] of visits.entries()) {
        coverage[j] = coverage[j]! + Number(v[t.truth]! > 0);
        usefulVisits[j] = usefulVisits[j]! + v[t.truth]!;
      }
    }
    return {arm, brier:loss/matched, top, meanTrueShare:usefulMass/matched, coverage, usefulVisits};
  });
  return {condition, matched, noAnswer:trials.length-matched, results};
});
process.stdout.write(JSON.stringify({synthetic:true, calibration, seeds, holdout})+'\n');
