/** Finite competing interpretations shared by provisional perception and draft scheduling. */
export type EvidenceSource = 'auditory' | 'visual' | 'body';
export type Alternative = Readonly<{ intent: string; mass: number }>;
type Observation = Readonly<{ revision: number; atMs: number; logRatios: readonly number[] }>;

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));
function finite(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value) || value < lo || value > hi) throw new RangeError('forecast value');
  return value;
}

export type EvidenceWeights = Readonly<Record<EvidenceSource, number>>;
const unitWeights: EvidenceWeights = Object.freeze({ auditory: 1, visual: 1, body: 1 });

/** Supervised log-loss calibration; the fixed sensory gain of one can only move within its radius. */
export class EvidenceGains {
  private weights: Record<EvidenceSource, number> = { ...unitWeights };
  private readonly radius: number;

  constructor(radius: number) { this.radius = finite(radius, 0, .75); }
  snapshot(): EvidenceWeights { return Object.freeze({ ...this.weights }); }
  update(gradient: Readonly<Partial<EvidenceWeights>>, rate: number): void {
    finite(rate, 0, 1);
    const next = { ...this.weights };
    for (const source of ['auditory', 'visual', 'body'] as const) {
      const signal = gradient[source];
      if (signal === undefined) continue;
      next[source] = clamp(next[source] + rate * finite(signal, -12, 12), 1 - this.radius, 1 + this.radius);
    }
    this.weights = next;
  }
}

/** Mass within one observation is mutually exclusive. Different channels must provide calibrated,
 * conditionally independent evidence against the same base rates. Correlated ASR revisions replace. */
export class WakingHypotheses {
  private readonly labels: readonly string[];
  private readonly prior: readonly number[];
  private readonly halfLifeMs: number;
  private readonly gains: EvidenceWeights;
  private readonly observations = new Map<EvidenceSource, Observation>();

  constructor(baseRates: Readonly<Record<string, number>>, halfLifeMs = 1000, gains: EvidenceWeights = unitWeights) {
    this.gains = Object.freeze({ auditory: finite(gains.auditory, .25, 1.75),
      visual: finite(gains.visual, .25, 1.75), body: finite(gains.body, .25, 1.75) });
    this.labels = Object.freeze(Object.keys(baseRates));
    if (this.labels.length < 2 || this.labels.length > 8 || this.labels.some(label => !label)) throw new RangeError('intents');
    const weights = this.labels.map(label => finite(baseRates[label]!, Number.MIN_VALUE, 1));
    const sum = weights.reduce((total, weight) => total + weight, 0);
    this.prior = Object.freeze(weights.map(weight => weight / sum));
    this.halfLifeMs = finite(halfLifeMs, Number.MIN_VALUE, Number.MAX_SAFE_INTEGER);
  }

  observe(source: EvidenceSource, revision: number, atMs: number, alternatives: readonly Alternative[]): boolean {
    if (!['auditory', 'visual', 'body'].includes(source) || !Number.isSafeInteger(revision) || revision < 0) throw new RangeError('observation');
    finite(atMs, 0, Number.MAX_SAFE_INTEGER);
    const old = this.observations.get(source);
    if (old && (revision < old.revision || atMs < old.atMs || (revision === old.revision && atMs === old.atMs))) return false;
    if (!alternatives.length || alternatives.length > 32) throw new RangeError('alternatives');
    const mass = this.labels.map(() => 0);
    for (const candidate of alternatives) {
      const index = this.labels.indexOf(candidate.intent);
      if (index < 0) throw new RangeError('unknown intent');
      mass[index] = mass[index]! + finite(candidate.mass, 0, 1);
    }
    const sum = mass.reduce((total, value) => total + value, 0);
    if (!(sum > 0)) throw new RangeError('empty evidence');
    // Keep alternatives recoverable even after an overconfident partial observation.
    const logRatios = mass.map((m, i) => clamp(Math.log((m / sum) / this.prior[i]!), -6, 6));
    this.observations.set(source, { revision, atMs, logRatios });
    return true;
  }

  probabilities(atMs: number): Readonly<Record<string, number>> {
    finite(atMs, 0, Number.MAX_SAFE_INTEGER);
    const scores = this.prior.map(Math.log);
    for (const [source, obs] of this.observations) {
      if (obs.atMs > atMs) continue;
      const freshness = 2 ** (-(atMs - obs.atMs) / this.halfLifeMs);
      obs.logRatios.forEach((ratio, i) => { scores[i] = scores[i]! + this.gains[source] * freshness * ratio; });
    }
    const maximum = Math.max(...scores), weights = scores.map(score => Math.exp(score - maximum));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return Object.freeze(Object.fromEntries(this.labels.map((label, i) => [label, weights[i]! / total])));
  }

  /** Requires a separately labelled outcome; the predicted winner is never a label. */
  scoreGradient(label: string, atMs: number): Readonly<Partial<EvidenceWeights>> {
    const target = this.labels.indexOf(label);
    if (target < 0) throw new RangeError('unknown label');
    const p = this.probabilities(atMs), gradient: Partial<Record<EvidenceSource, number>> = {};
    for (const [source, obs] of this.observations) {
      if (obs.atMs > atMs) continue;
      const expected = this.labels.reduce((sum, key, i) => sum + p[key]! * obs.logRatios[i]!, 0);
      gradient[source] = clamp((obs.logRatios[target]! - expected) * 2 ** (-(atMs - obs.atMs) / this.halfLifeMs), -12, 12);
    }
    return Object.freeze(gradient);
  }
}

/**
 * Estimate whether a categorical cue carries semantic information. Mix a label-dependent
 * confusion matrix with an independent cue-frequency model. Both have uniform Dirichlet
 * priors. A channel may attract attention while providing zero evidence about a particular intent.
 */
export class CategoricalCue {
  private readonly labels: readonly string[];
  private readonly counts: number[][];
  private readonly rows: number[];
  private readonly columns: number[];
  private total = 0;
  private logOdds = 0;

  constructor(labels: readonly string[]) {
    if (labels.length < 2 || labels.length > 8 || new Set(labels).size !== labels.length) throw new RangeError('cue labels');
    this.labels = Object.freeze([...labels]);
    this.rows = labels.map(() => 0); this.columns = labels.map(() => 0);
    this.counts = labels.map(() => labels.map(() => 0));
  }
  get samples(): number { return this.total; }
  get associationProbability(): number { return 1 / (1 + Math.exp(-this.logOdds)); }
  observeConfirmed(truth: string, cue: string): void {
    const i = this.labels.indexOf(truth), j = this.labels.indexOf(cue), n = this.labels.length;
    if (i < 0 || j < 0) throw new RangeError('unlabelled cue');
    const dependent = (1 + this.counts[i]![j]!) / (n + this.rows[i]!);
    const independent = (1 + this.columns[j]!) / (n + this.total);
    this.logOdds += Math.log(dependent / independent);
    this.rows[i]!++; this.columns[j]!++; this.counts[i]![j]!++; this.total++;
  }
  alternatives(cue: string, baseRates: Readonly<Record<string, number>>): readonly Alternative[] {
    const j = this.labels.indexOf(cue), n = this.labels.length;
    if (j < 0) throw new RangeError('unknown cue');
    const w = this.associationProbability, pooled = (1 + this.columns[j]!) / (n + this.total);
    const mass = this.labels.map((label, i) => finite(baseRates[label]!, Number.MIN_VALUE, 1)
      * (w * (1 + this.counts[i]![j]!) / (n + this.rows[i]!) + (1 - w) * pooled));
    const total = mass.reduce((s,v) => s + v, 0);
    return this.labels.map((intent, i) => ({ intent, mass: mass[i]! / total }));
  }
}

/** Fixed initial expectation with a bounded learned timing correction. A censored observation is a
 * lower bound on cost and can only increase the estimate. No label is inferred from a draft. */
export class BoundedTiming {
  private readonly initialMs: number;
  private readonly radiusMs: number;
  private deltaMs = 0;

  constructor(initialMs: number, maxCorrectionFraction: number) {
    this.initialMs = finite(initialMs, 0, 60000);
    this.radiusMs = this.initialMs * finite(maxCorrectionFraction, 0, .75);
  }
  get estimateMs(): number { return this.initialMs + this.deltaMs; }
  observe(elapsedMs: number, completed: boolean): void {
    finite(elapsedMs, 0, Number.MAX_SAFE_INTEGER);
    const error = elapsedMs - this.estimateMs;
    if (!completed && error <= 0) return;
    this.deltaMs = clamp(this.deltaMs + .25 * error, -this.radiusMs, this.radiusMs);
  }
}
