import { isProxy } from 'node:util/types';

export const CLAIM_LABELS = Object.freeze(['entails', 'contradicts', 'neutral'] as const);
export const CLAIM_GROUPS = Object.freeze(['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'] as const);
export const CLAIM_CLASSIFICATION_LIMITS = Object.freeze({
  items: 4096, predictions: 4096, families: 1024, languages: 64, identifierCodeUnits: 256,
});
export type ClaimClassLabel = typeof CLAIM_LABELS[number];
export type ClaimClassGroup = typeof CLAIM_GROUPS[number];
export type ClaimClassificationGold = Readonly<{
  itemId: string; label: ClaimClassLabel; group: ClaimClassGroup; familyId: string; language: string;
}>;
export type ClaimClassificationPrediction = Readonly<{ itemId: string; label: unknown }>;
export type ClaimClassificationInput = Readonly<{
  gold: readonly ClaimClassificationGold[]; prediction: readonly ClaimClassificationPrediction[];
}>;
export type ClaimExactRatio = Readonly<{ numerator: string; denominator: string }>;
export type ClaimThreeCounts = readonly [number, number, number];
export type ClaimConfusionMatrix = readonly [ClaimThreeCounts, ClaimThreeCounts, ClaimThreeCounts];
export type ClaimClassificationMetrics = Readonly<{
  n: number; correct: number; validPredictions: number; missing: number; invalid: number; familyCount: number;
  /** Rows are gold, columns are prediction, both in CLAIM_LABELS order. */
  confusion: ClaimConfusionMatrix; invalidByGold: ClaimThreeCounts; missingByGold: ClaimThreeCounts;
  /** Fixed three-class mean; a zero-denominator class contributes zero. n=0 yields null. */
  macroF1: number | null; accuracy: number | null;
  exact: Readonly<{ macroF1: ClaimExactRatio | null; accuracy: ClaimExactRatio | null }>;
}>;
export type ClaimGateDecision = 'PASS' | 'FAIL' | 'UNAVAILABLE';
export type ClaimPointGate = Readonly<{ decision: ClaimGateDecision; threshold: ClaimExactRatio }>;
export type ClaimBootstrapInterval = Readonly<{
  status: 'AVAILABLE' | 'UNAVAILABLE'; lower: number | null; upper: number | null;
  validReplicates: number; emptyReplicates: number;
}>;
export type ClaimClassificationFailure =
  | 'INVALID_INPUT' | 'LIMIT_EXCEEDED' | 'FAMILY_ID_REQUIRED'
  | 'DUPLICATE_GOLD_ID' | 'DUPLICATE_PREDICTION_ID' | 'UNKNOWN_PREDICTION_ID';
export type ClaimClassificationResult =
  | Readonly<{ status: 'REFUSED'; reason: ClaimClassificationFailure }>
  | Readonly<{
      status: 'SCORED'; overall: ClaimClassificationMetrics;
      groups: Readonly<Record<ClaimClassGroup, ClaimClassificationMetrics>>;
      languages: readonly Readonly<{ language: string; metrics: ClaimClassificationMetrics }>[];
      gates: Readonly<{
        decision: ClaimGateDecision; macroF1: ClaimPointGate; T6Accuracy: ClaimPointGate; T7Accuracy: ClaimPointGate;
      }>;
      intervals: Readonly<{
        method: 'FAMILY_CLUSTER_PERCENTILE'; seed: 20261106; replicates: 1000; confidence: 0.95;
        prng: 'MULBERRY32_U32'; quantile: 'TYPE7_LINEAR';
        scope: 'CONDITIONAL_ON_RETAINED_DEVELOPMENT_FAMILIES'; usedForPointGates: false;
        overallMacroF1: ClaimBootstrapInterval;
        groupAccuracy: Readonly<Record<ClaimClassGroup, ClaimBootstrapInterval>>;
      }>;
    }>;

class InputFailure extends Error {
  readonly reason: ClaimClassificationFailure;
  constructor(reason: ClaimClassificationFailure) { super(reason); this.reason = reason; }
}
function reject(reason: ClaimClassificationFailure): never { throw new InputFailure(reason); }

/** Read only own data properties: malformed envelopes never execute caller accessors. */
function record(value: unknown, allowed: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)) return reject('INVALID_INPUT');
  const proto: unknown = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) return reject('INVALID_INPUT');
  const keys = Reflect.ownKeys(value);
  if (keys.some(key => typeof key !== 'string' || !allowed.includes(key))) return reject('INVALID_INPUT');
  const result = Object.create(null) as Record<string, unknown>;
  for (const key of keys as string[]) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key)!;
    if (!('value' in descriptor) || !descriptor.enumerable) return reject('INVALID_INPUT');
    result[key] = descriptor.value;
  }
  return result;
}
function array(value: unknown, limit: number): unknown[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)) return reject('INVALID_INPUT');
  if (value.length > limit) return reject('LIMIT_EXCEEDED');
  if (Reflect.ownKeys(value).length !== value.length + 1) return reject('INVALID_INPUT');
  const result: unknown[] = [];
  for (let i = 0; i < value.length; i++) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(i));
    if (descriptor === undefined || !('value' in descriptor) || !descriptor.enumerable) return reject('INVALID_INPUT');
    result.push(descriptor.value);
  }
  return result;
}
function identifier(value: unknown, family = false): string {
  if (typeof value !== 'string' || value.trim().length === 0) return reject(family ? 'FAMILY_ID_REQUIRED' : 'INVALID_INPUT');
  if (value.length > CLAIM_CLASSIFICATION_LIMITS.identifierCodeUnits) return reject('LIMIT_EXCEEDED');
  return value; // No case folding, trimming, coercion or Unicode normalization.
}
function labelIndex(value: unknown): number {
  // Do not inspect, stringify or retain an invalid label (including proxies or cyclic objects).
  return value === 'entails' ? 0 : value === 'contradicts' ? 1 : value === 'neutral' ? 2 : -1;
}
type Row = { itemId: string; label: number; group: number; familyId: string; language: string };
function capture(input: unknown): { gold: Row[]; prediction: Map<string, number> } {
  const envelope = record(input, ['gold', 'prediction']);
  const ids = new Set<string>(), families = new Set<string>(), languages = new Set<string>();
  const gold = array(envelope.gold, CLAIM_CLASSIFICATION_LIMITS.items).map(value => {
    const r = record(value, ['itemId', 'label', 'group', 'familyId', 'language']);
    const itemId = identifier(r.itemId), familyId = identifier(r.familyId, true), language = identifier(r.language);
    const label = labelIndex(r.label), group = CLAIM_GROUPS.indexOf(r.group as ClaimClassGroup);
    if (label < 0 || group < 0) return reject('INVALID_INPUT');
    if (ids.has(itemId)) return reject('DUPLICATE_GOLD_ID');
    ids.add(itemId); families.add(familyId); languages.add(language);
    if (families.size > CLAIM_CLASSIFICATION_LIMITS.families || languages.size > CLAIM_CLASSIFICATION_LIMITS.languages)
      return reject('LIMIT_EXCEEDED');
    return { itemId, label, group, familyId, language };
  });
  const prediction = new Map<string, number>();
  for (const value of array(envelope.prediction, CLAIM_CLASSIFICATION_LIMITS.predictions)) {
    const r = record(value, ['itemId', 'label']), itemId = identifier(r.itemId);
    if (prediction.has(itemId)) return reject('DUPLICATE_PREDICTION_ID');
    if (!ids.has(itemId)) return reject('UNKNOWN_PREDICTION_ID');
    prediction.set(itemId, labelIndex(r.label));
  }
  return { gold, prediction };
}

type Rational = { n: bigint; d: bigint };
function rational(n: bigint, d: bigint): Rational {
  let a = n, b = d;
  while (b !== 0n) { const remainder = a % b; a = b; b = remainder; }
  return { n: n / a, d: d / a };
}
function exact(value: Rational): ClaimExactRatio {
  return { numerator: value.n.toString(), denominator: value.d.toString() };
}
type Tally = { cells: number[]; families: Set<string> };
function tally(): Tally { return { cells: Array<number>(15).fill(0), families: new Set() }; }
// Each gold row has three valid prediction columns, one invalid column and one missing column.
function denominators(cells: readonly number[], label: number): { tp: number; denominator: number } {
  let goldN = 0, predictedN = 0;
  for (let column = 0; column < 5; column++) goldN += cells[label * 5 + column]!;
  for (let row = 0; row < 3; row++) predictedN += cells[row * 5 + label]!;
  return { tp: cells[label * 5 + label]!, denominator: goldN + predictedN };
}
function macroExact(cells: readonly number[]): Rational {
  let sum: Rational = { n: 0n, d: 1n };
  for (let label = 0; label < 3; label++) {
    const { tp, denominator } = denominators(cells, label);
    if (denominator !== 0) {
      const n = BigInt(2 * tp), d = BigInt(denominator);
      sum = rational(sum.n * d + n * sum.d, sum.d * d);
    }
  }
  return rational(sum.n, sum.d * 3n);
}
function macroNumber(cells: readonly number[]): number {
  let sum = 0;
  for (let label = 0; label < 3; label++) {
    const { tp, denominator } = denominators(cells, label);
    if (denominator !== 0) sum += 2 * tp / denominator;
  }
  return sum / 3;
}
function metrics(t: Tally): ClaimClassificationMetrics {
  const c = t.cells, n = c.reduce((sum, count) => sum + count, 0);
  const correct = c[0]! + c[6]! + c[12]!;
  const invalidByGold: ClaimThreeCounts = [c[3]!, c[8]!, c[13]!];
  const missingByGold: ClaimThreeCounts = [c[4]!, c[9]!, c[14]!];
  const invalid = invalidByGold.reduce((sum, count) => sum + count, 0);
  const missing = missingByGold.reduce((sum, count) => sum + count, 0);
  const f1 = n === 0 ? null : macroExact(c), accuracy = n === 0 ? null : rational(BigInt(correct), BigInt(n));
  return {
    n, correct, validPredictions: n - missing - invalid, missing, invalid, familyCount: t.families.size,
    confusion: [[c[0]!, c[1]!, c[2]!], [c[5]!, c[6]!, c[7]!], [c[10]!, c[11]!, c[12]!]],
    invalidByGold, missingByGold,
    macroF1: f1 === null ? null : Number(f1.n) / Number(f1.d),
    accuracy: accuracy === null ? null : Number(accuracy.n) / Number(accuracy.d),
    exact: { macroF1: f1 === null ? null : exact(f1), accuracy: accuracy === null ? null : exact(accuracy) },
  };
}
function gate(value: ClaimExactRatio | null, n: bigint, d: bigint): ClaimPointGate {
  return {
    decision: value === null ? 'UNAVAILABLE' : BigInt(value.numerator) * d >= n * BigInt(value.denominator) ? 'PASS' : 'FAIL',
    threshold: exact({ n, d }),
  };
}
function byGroup<T>(values: readonly T[]): Record<ClaimClassGroup, T> {
  return Object.fromEntries(CLAIM_GROUPS.map((group, i) => [group, values[i]!])) as Record<ClaimClassGroup, T>;
}
type Cluster = { cells: number[]; groupN: number[]; groupCorrect: number[] };
function cluster(): Cluster { return { cells: Array<number>(15).fill(0), groupN: Array<number>(7).fill(0), groupCorrect: Array<number>(7).fill(0) }; }
/** Type 7: h=(m-1)p, linear interpolation in the sorted nonempty replicates.
 * https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html
 */
function interval(values: number[]): ClaimBootstrapInterval {
  if (values.length === 0) return { status: 'UNAVAILABLE', lower: null, upper: null, validReplicates: 0, emptyReplicates: 1000 };
  values.sort((a, b) => a - b);
  const quantile = (p: number): number => {
    const h = (values.length - 1) * p, lo = Math.floor(h), hi = Math.ceil(h);
    return values[lo]! + (h - lo) * (values[hi]! - values[lo]!);
  };
  return { status: 'AVAILABLE', lower: quantile(0.025), upper: quantile(0.975),
    validReplicates: values.length, emptyReplicates: 1000 - values.length };
}
function bootstrap(clusters: readonly Cluster[]): Extract<ClaimClassificationResult, { status: 'SCORED' }>['intervals'] {
  const overall: number[] = [], groups = CLAIM_GROUPS.map(() => [] as number[]);
  // Mulberry32, unsigned arithmetic; exactly one u32 per family draw. No ambient RNG or order-dependent input keys.
  let state = 20261106;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
  if (clusters.length > 0) for (let replicate = 0; replicate < 1000; replicate++) {
    const sum = cluster(), multiplicity = new Uint16Array(clusters.length);
    for (let draw = 0; draw < clusters.length; draw++) {
      const index = Math.floor(next() * clusters.length / 0x100000000);
      multiplicity[index] = multiplicity[index]! + 1;
    }
    for (let index = 0; index < clusters.length; index++) {
      const weight = multiplicity[index]!;
      if (weight === 0) continue;
      const sampled = clusters[index]!;
      for (let cell = 0; cell < 15; cell++) sum.cells[cell] = sum.cells[cell]! + weight * sampled.cells[cell]!;
      for (let group = 0; group < 7; group++) {
        sum.groupN[group] = sum.groupN[group]! + weight * sampled.groupN[group]!;
        sum.groupCorrect[group] = sum.groupCorrect[group]! + weight * sampled.groupCorrect[group]!;
      }
    }
    overall.push(macroNumber(sum.cells));
    for (let group = 0; group < 7; group++) if (sum.groupN[group]! > 0)
      groups[group]!.push(sum.groupCorrect[group]! / sum.groupN[group]!);
  }
  return {
    method: 'FAMILY_CLUSTER_PERCENTILE', seed: 20261106, replicates: 1000, confidence: 0.95,
    prng: 'MULBERRY32_U32', quantile: 'TYPE7_LINEAR',
    scope: 'CONDITIONAL_ON_RETAINED_DEVELOPMENT_FAMILIES', usedForPointGates: false,
    overallMacroF1: interval(overall), groupAccuracy: byGroup(groups.map(interval)),
  };
}
function frozen<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) frozen(child);
    Object.freeze(value);
  }
  return value;
}

/** Pure bounded scorer; no claim text, I/O, model calls, calibration or population-coverage claim.
 * Missing/invalid predictions remain false negatives. Duplicate and unknown IDs refuse the whole batch.
 * Resample F entire families F times with replacement, retaining multiplicity and all rows; never resample rows iid.
 * Percentile intervals are conditional on retained development families, omit explicitly counted empty group
 * replicates, and do not enter the exact point gates. They are not sealed evaluation or calibration evidence.
 */
export function scoreClaimClassifications(input: ClaimClassificationInput): ClaimClassificationResult {
  let captured: ReturnType<typeof capture>;
  try { captured = capture(input); }
  catch (error) {
    if (error instanceof InputFailure) return frozen({ status: 'REFUSED', reason: error.reason });
    throw error;
  }
  const overall = tally(), groups = CLAIM_GROUPS.map(tally);
  const languages = new Map<string, Tally>(), clusters = new Map<string, Cluster>();
  for (const row of captured.gold) {
    const predicted = captured.prediction.get(row.itemId), column = predicted === undefined ? 4 : predicted < 0 ? 3 : predicted;
    const cell = row.label * 5 + column;
    let language = languages.get(row.language);
    if (language === undefined) { language = tally(); languages.set(row.language, language); }
    for (const t of [overall, groups[row.group]!, language]) {
      t.cells[cell] = t.cells[cell]! + 1; t.families.add(row.familyId);
    }
    let family = clusters.get(row.familyId);
    if (family === undefined) { family = cluster(); clusters.set(row.familyId, family); }
    family.cells[cell] = family.cells[cell]! + 1;
    family.groupN[row.group] = family.groupN[row.group]! + 1;
    if (column === row.label) family.groupCorrect[row.group] = family.groupCorrect[row.group]! + 1;
  }
  const overallMetrics = metrics(overall), groupMetrics = byGroup(groups.map(metrics));
  const macroF1 = gate(overallMetrics.exact.macroF1, 17n, 20n);
  const T6Accuracy = gate(groupMetrics.T6.exact.accuracy, 3n, 4n), T7Accuracy = gate(groupMetrics.T7.exact.accuracy, 3n, 4n);
  const gates = [macroF1, T6Accuracy, T7Accuracy].map(g => g.decision);
  return frozen({
    status: 'SCORED', overall: overallMetrics, groups: groupMetrics,
    languages: [...languages.keys()].sort().map(language => ({ language, metrics: metrics(languages.get(language)!) })),
    gates: { decision: gates.includes('FAIL') ? 'FAIL' : gates.includes('UNAVAILABLE') ? 'UNAVAILABLE' : 'PASS',
      macroF1, T6Accuracy, T7Accuracy },
    intervals: bootstrap([...clusters.keys()].sort().map(family => clusters.get(family)!)),
  });
}
