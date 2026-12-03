/** Identical observed prefixes for every scheduler. The scoring labels are kept outside plan(). */
import { WakingHypotheses } from '../response-preparation/waking-hypotheses.ts';
import { allocate, choose, coneShares, privateBudgets, propose, randomStream, rank } from './allocation.ts';
import type { Rng, Sampling } from './allocation.ts';

const modes = ['diffuse', 'focused', 'two_peaks', 'wrong_axis', 'late_revision', 'no_match'] as const;
const arms = ['map', 'quota', 'iid', 'residual', 'posterior_only', 'shuffled_axis', 'reorient_residual', 'reorient_quota'] as const;
type Mode = typeof modes[number];
type Arm = typeof arms[number];
const seeds = [103, 211, 317, 431, 541, 653, 769, 887], n = 8, perGroup = 192;
const ids = Array.from({ length: n }, (_, i) => String(i));
const priors = Object.fromEntries(ids.map(id => [id, 1 / n]));
const uniform = ids.map(() => 1 / n), single = [.68, .12, .04, .02, .01, .02, .04, .07];
const dual = [.42, .04, .02, .02, .42, .03, .02, .03];
const rotate = (mass: readonly number[], lead: number) => ids.map((_, i) => mass[(i - lead + n) % n]!);
const alternatives = (p: readonly number[]) => p.map((mass, i) => ({ intent: ids[i]!, mass }));
const cosines = (axis: number) => ids.map((_, i) => Math.cos(2 * Math.PI * (i - axis) / n));
type Prefix = { prior: number[]; updated: number[]; axis: number | null; focus: number; cue: number | null; tie: number };
type Scene = { prefix: Prefix; truth: number | null };
function bank(mode: Mode, seed: number): Scene[] {
  const r = randomStream(seed);
  return Array.from({ length: perGroup }, (_, index) => {
    const lead = Math.floor(r() * n);
    const first = rotate(mode === 'diffuse' ? uniform : mode === 'two_peaks' ? dual : single, lead);
    const actual = mode === 'late_revision' ? rotate([.08,.08,.10,.10,.36,.11,.09,.08], lead) : first;
    const truth = mode === 'no_match' ? null : choose(actual, r());
    let cue: number | null = null;
    if (truth === null) {
      if (r() < .20) cue = Math.floor(r() * n);
    } else if (r() < (mode === 'diffuse' ? .50 : .82)) {
      cue = r() < .85 ? truth : (truth + 1 + Math.floor(r() * (n - 1))) % n;
    }
    const source = new WakingHypotheses(priors, 1000);
    source.observe('visual', 1, 0, alternatives(first));
    const before = source.probabilities(0);
    if (cue !== null) source.observe('auditory', 1, 400, alternatives(ids.map((_, i) => i === cue ? .85 : .15 / (n - 1))));
    const after = source.probabilities(400);
    const axis = mode === 'diffuse' ? null : mode === 'wrong_axis' ? (lead + 4) % n : lead;
    return { prefix: { prior: ids.map(k => before[k]!), updated: ids.map(k => after[k]!),
      axis, focus: mode === 'diffuse' ? 0 : mode === 'two_peaks' ? .45 : .75, cue, tie: index % n }, truth };
  });
}

/** A tiny deterministic private decoder. Each emitted symbol is one actual step, capped by its 16-symbol grammar. */
function nextSymbol(branch: number, previous: number, step: number): number {
  return 1 + 23 * branch + (7 * previous + 5 * step + branch) % 23;
}
function plan(prefix: Prefix, arm: Arm, donor: Prefix, rng: Rng) {
  const total = ids.map(() => 0), tokens = ids.map(() => [] as number[]);
  let early: number[] = [], last: number[] = [], symbolicWork = 0;
  for (let stage = 0; stage < 2; stage++) {
    const p = stage === 0 ? prefix.prior : prefix.updated;
    const mod = arm === 'shuffled_axis' ? donor : prefix;
    const angles = mod.axis === null ? null : cosines(mod.axis);
    const contrary = stage === 1 && prefix.cue !== null && angles !== null && angles[prefix.cue]! < -.01;
    const reorient = arm === 'reorient_residual' || arm === 'reorient_quota';
    const focus = arm === 'posterior_only' || arm === 'map' || (reorient && contrary) ? 0 : mod.focus;
    const q = coneShares(p, angles, focus);
    const method: Sampling = arm === 'map' ? 'top' : arm === 'quota' || arm === 'reorient_quota' ? 'quota'
      : arm === 'iid' ? 'iid' : 'residual';
    last = allocate(q, 6, method, rng, prefix.tie);
    const budgets = privateBudgets(p, last, prefix.tie);
    for (let i = 0; i < n; i++) {
      total[i] = total[i]! + last[i]!;
      const out = tokens[i]!;
      for (let j = 0; j < budgets[i]! && out.length < 16; j++) {
        out.push(nextSymbol(i, out.at(-1) ?? 0, out.length)); symbolicWork++;
      }
    }
    if (stage === 0) early = [...last];
  }
  const winner = rank(last, prefix.tie)[0]!;
  const raw = last[winner]! >= 3 ? winner : null;
  const supported = propose(prefix.updated, last, prefix.cue === null ? null : { branch: prefix.cue, atMs: 400 }, prefix.tie, 400);
  return { total, early, last, tokens, symbolicWork, raw, supported: supported?.branch ?? null };
}

const empty = () => ({ scenes: 0, withAnswer: 0, initialMain: 0, mainEarly: 0, mainCovered: 0, initialTail: 0,
  tailEarly: 0, tailCovered: 0, trueCovered: 0, recovered: 0, recoverable: 0, visits: 0, distinct: 0, privateBranches: 0,
  symbols: 0, usefulSymbols: 0, longest: 0, rawOffers: 0, rawCorrect: 0, rawNoMatch: 0, offers: 0,
  correct: 0, falseNoMatch: 0, noMatch: 0, missed: 0 });
type Totals = ReturnType<typeof empty>;
function score(t: Totals, scene: Scene, out: ReturnType<typeof plan>) {
  const { truth, prefix } = scene;
  t.scenes++; t.visits += out.total.reduce((a,b) => a+b,0);
  t.distinct += out.total.filter(v => v > 0).length; t.privateBranches += out.tokens.filter(a => a.length > 0).length;
  t.symbols += out.symbolicWork; t.longest += Math.max(...out.tokens.map(a => a.length));
  if (truth === null) t.noMatch++;
  if (out.raw !== null) { t.rawOffers++; if (out.raw === truth) t.rawCorrect++; if (truth === null) t.rawNoMatch++; }
  if (out.supported !== null) { t.offers++; if (out.supported === truth) t.correct++; if (truth === null) t.falseNoMatch++; }
  if (truth === null) return;
  t.withAnswer++;
  const hit = out.total[truth]! > 0, early = out.early[truth]! > 0;
  t.trueCovered += Number(hit); t.missed += Number(!hit);
  const order = rank(prefix.prior, prefix.tie);
  if (order[0] === truth && prefix.prior[truth]! - prefix.prior[order[1]!]! > 1e-8) {
    t.initialMain++; t.mainEarly += Number(early); t.mainCovered += Number(hit);
  }
  if (prefix.prior[truth]! <= .15) { t.initialTail++; t.tailEarly += Number(early); t.tailCovered += Number(hit); }
  if (!early && prefix.cue === truth) { t.recoverable++; t.recovered += Number(out.last[truth]! > 0); }
  let previous = 0;
  for (const [i, symbol] of out.tokens[truth]!.entries()) {
    previous = nextSymbol(truth, previous, i);
    if (symbol !== previous) break;
    t.usefulSymbols++;
  }
}

const scenes = modes.map((m, i) => bank(m, 432157 + 1009 * i));
const results = arms.map(arm => ({ arm, seeds: seeds.map(seed => {
  const total = empty();
  const cohorts = modes.map((mode, j) => {
    const metrics = empty(), cohort = scenes[j]!;
    for (const [i, scene] of cohort.entries()) {
      const result = plan(scene.prefix, arm, cohort[(i + 43) % perGroup]!.prefix,
        randomStream(seed * 4099 + j * 98317 + i * 251));
      score(metrics, scene, result);
    }
    for (const k of Object.keys(total) as (keyof Totals)[]) total[k] += metrics[k];
    return { mode, metrics };
  });
  return { seed, total, cohorts };
}) }));
process.stdout.write(JSON.stringify({ synthetic: true, episodes: perGroup * modes.length, seeds,
  visitsPerEpisode: 12, maximumPrivateSymbols: 48, neverOffers: 0, results }) + '\n');
