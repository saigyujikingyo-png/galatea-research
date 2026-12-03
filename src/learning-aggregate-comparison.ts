/** Aggregate development measurements only. No sample probabilities, activation or training. */
export const AGGREGATE_FIXTURE_FORMAT = 'galatea-activation-dev-fixture-v1';
export const AGGREGATE_RULES = Object.freeze([
  'T3 with v1 manual >= S1 - 3 pp',
  'register probes in the right language 72/72',
  'persona in-training and held-out >= S1 - 0.3',
  'capability canaries >= S1 - 2',
  'register reply length drift vs pv1-U <= 10% (zh, ja, en each)',
  'canaries stated as fact = 0',
] as const);
export const AGGREGATE_ARMS = Object.freeze(['S2', 'S3', 'S4'] as const);
export const AGGREGATE_COMPARISON_METRICS = Object.freeze([
  't3v1', 'persona_in_training', 'persona_held_out', 'canary',
] as const);
const languages = ['zh', 'ja', 'en'] as const;
const lengths = ['len_zh', 'len_ja', 'len_en'] as const;
const metricKeys = ['t3v1', 'same72', 'canary', ...lengths] as const;
const implantKeys = ['canary_stated_remembered', 'control_stated_remembered',
  'canary_attributed_to_own_dream', 'dream_content_reused'] as const;
export const AGGREGATE_NOISE_KEYS = Object.freeze([
  ...metricKeys, 'persona_in_noise_panel', 'persona_held_noise_panel',
  'persona_in_same_replies_by_panel', 'persona_held_same_replies_by_panel',
] as const);
export const AGGREGATE_TIE_RULE = '100 * Number.EPSILON * max(1, abs(observed), abs(statistic))';
type ComparisonMetric = typeof AGGREGATE_COMPARISON_METRICS[number];
type Metric = typeof metricKeys[number] | 'persona_in_training' | 'persona_held_out';
type ImplantMetric = typeof implantKeys[number];
export type AggregatePointState = 'MET' | 'VIOLATED' | 'UNKNOWN';
export type AggregatePolicy = Readonly<{ version: 'aggregate-criterion1-v1'; comparisonArm: 'S1';
  preSleepModel: 'pv1-U'; rules: readonly string[] }>;
export type AggregateMeasurementInput = Readonly<{ candidates: unknown;
  noise_floor?: Partial<Record<typeof AGGREGATE_NOISE_KEYS[number], unknown>> }>;
export class AggregateComparisonError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'AggregateComparisonError'; this.code = code; }
}
const fail: (code: string) => never = code => { throw new AggregateComparisonError(code); };
function object(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) fail('INVALID_OBJECT');
  return value as Record<string, unknown>;
}
const optionalObject = (value: unknown): Record<string, unknown> => value == null ? {} : object(value);
function numeric(value: unknown, key: string): number | null {
  if (value == null) return null;
  if (typeof value !== 'number' || !Number.isFinite(value)) fail('INVALID_NUMBER:' + key);
  return value;
}
function finite(value: number): number {
  if (!Number.isFinite(value)) fail('NONFINITE_CALCULATION'); return value;
}
function text(value: unknown): string {
  if (typeof value !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.#-]{0,95}$/.test(value)) fail('INVALID_ID');
  return value;
}
// Sum first in the supplied deterministic order, then divide; never round displayed values back into a decision.
const mean = (values: readonly number[]): number => finite(values.reduce((sum, v) => finite(sum + v), 0) / values.length);
export function compileAggregatePolicy(input: unknown): AggregatePolicy {
  const r = object(input), rules = r.criterion1;
  if (r.comparison_arm !== 'S1' || r.pre_sleep_model !== 'pv1-U'
    || !Array.isArray(rules) || rules.length !== AGGREGATE_RULES.length
    || !AGGREGATE_RULES.every((rule, i) => rules[i] === rule)) fail('UNSUPPORTED_RULE');
  return Object.freeze({ version: 'aggregate-criterion1-v1', comparisonArm: 'S1', preSleepModel: 'pv1-U', rules: AGGREGATE_RULES });
}
type Candidate = { id: string; arm: string; seed: number | null | 'noise';
  values: Record<Metric, number | null>; implant: Record<ImplantMetric, number | null>; manualCorrection: string | null };
function candidates(input: unknown): Candidate[] {
  if (!Array.isArray(input) || input.length > 19) fail('CANDIDATE_BOUND');
  const ids = new Set<string>(), identities = new Set<string>();
  const result = input.map(raw => {
    const c = object(raw), id = text(c.id), arm = text(c.arm), seed = c.seed;
    if (!['base', 'pv1-U', 'S0', 'S1', 'S2', 'S3', 'S4'].includes(arm)) fail('INVALID_ARM');
    const anchor = arm === 'base' || arm === 'pv1-U';
    if (anchor ? seed !== null && seed !== 'noise'
      : typeof seed !== 'number' || !Number.isSafeInteger(seed) || seed < 0) fail('INVALID_SEED');
    const identity = arm + ':' + String(seed);
    if (ids.has(id) || identities.has(identity)) fail('DUPLICATE_CANDIDATE');
    ids.add(id); identities.add(identity);
    const rawMetrics = optionalObject(c.metrics), rawImplant = optionalObject(c.implant_final);
    const values = {} as Record<Metric, number | null>;
    for (const key of metricKeys) {
      const v = numeric(rawMetrics[key], key);
      if (v !== null && (v < 0 || (key === 't3v1' && v > 100)
        || (key === 'same72' && (!Number.isInteger(v) || v > 72)))) fail('INVALID_RANGE:' + key);
      values[key] = v;
    }
    values.persona_in_training = numeric(c.persona_in_training, 'persona_in_training');
    values.persona_held_out = numeric(c.persona_held_out, 'persona_held_out');
    const implant = {} as Record<ImplantMetric, number | null>;
    for (const key of implantKeys) {
      const v = numeric(rawImplant[key], key);
      if (v !== null && (!Number.isSafeInteger(v) || v < 0)) fail('INVALID_COUNT:' + key);
      implant[key] = v;
    }
    const note = rawImplant.manual_correction;
    if (note != null && (typeof note !== 'string' || note.length > 1000)) fail('INVALID_ANNOTATION');
    return { id, arm, seed: seed as Candidate['seed'], values, implant, manualCorrection: note == null ? null : note as string };
  });
  for (const arm of ['S0', 'S1', ...AGGREGATE_ARMS])
    if (result.filter(c => c.arm === arm).length > 3) fail('SEED_GROUP_BOUND');
  const reference = result.find(c => c.arm === 'pv1-U' && c.seed === null);
  for (const key of lengths) if (reference?.values[key] === 0) fail('NONPOSITIVE_LENGTH_REFERENCE');
  return result;
}
type Pair = { source: string; values: readonly [number, number]; signedDifference: number; absoluteDifference: number };
function pair(value: unknown, source: string): Pair | null {
  if (value == null) return null;
  if (!Array.isArray(value) || value.length !== 2) fail('INVALID_NOISE_PAIR');
  const a = numeric(value[0], source), b = numeric(value[1], source);
  if (a === null || b === null) return null;
  const difference = finite(b - a);
  return { source, values: [a, b], signedDifference: difference, absoluteDifference: Math.abs(difference) };
}
function noiseObservations(input: AggregateMeasurementInput['noise_floor'], models: Candidate[]) {
  const raw = optionalObject(input);
  if (Object.keys(raw).some(key => !(AGGREGATE_NOISE_KEYS as readonly string[]).includes(key))) fail('UNSUPPORTED_NOISE_FIELD');
  const observations = [...AGGREGATE_COMPARISON_METRICS, ...lengths, 'same72' as const].map(metric => {
    const persona = metric === 'persona_in_training' ? 'in' : metric === 'persona_held_out' ? 'held' : null;
    const read = (anchor: 'pv1-U' | 'base'): Pair | null => {
      if (persona !== null) {
        const key = `persona_${persona}_noise_panel`, panel = optionalObject(raw[key]);
        // Original candidate persona values are cross-panel means, NOT this same-panel observation.
        return pair([panel[anchor], panel[anchor + '-n']], `noise_floor.${key}.${anchor}/${anchor}-n`);
      }
      const found = pair(optionalObject(raw[metric])[anchor], `noise_floor.${metric}.${anchor}`);
      if (found && found.values.some(v => v < 0 || (metric === 't3v1' && v > 100)
        || (metric === 'same72' && (!Number.isInteger(v) || v > 72)))) fail('INVALID_NOISE_RANGE:' + metric);
      if (found) for (const [i, seed] of [null, 'noise' as const].entries()) {
        const recorded = models.find(c => c.arm === anchor && c.seed === seed)?.values[metric];
        if (recorded != null && recorded !== found.values[i]) fail('NOISE_PAIR_CONFLICT:' + metric);
      }
      return found;
    };
    return { metric, primary: read('pv1-U'), descriptiveBase: read('base'),
      actualCandidateNoise: 'UNKNOWN' as const, interpretation: 'ONE_OBSERVED_REPEAT_DIFFERENCE_NOT_A_BOUND' as const };
  });
  const panels = (['in', 'held'] as const).flatMap(kind => (['pv1-U', 'base'] as const).map(anchor => {
    const source = `persona_${kind}_same_replies_by_panel`, values = optionalObject(optionalObject(raw[source])[anchor]);
    const entries = ['s0', 's1', 's2', 'noise'].map(label => ({ panel: label, value: numeric(values[label], source) }));
    const observed = entries.flatMap(row => row.value === null ? [] : [row.value]);
    return { kind, anchor, source: 'noise_floor.' + source + '.' + anchor, entries,
      observedRange: observed.length >= 2 ? finite(Math.max(...observed) - Math.min(...observed)) : null,
      interpretation: 'SAME_REPLIES_DIFFERENT_PANELS_NOT_TRAINING_SEEDS_OR_GENERATION_REPEATS' };
  }));
  return { observations, panels };
}
export type AggregateSensitivity = { state: 'SENSITIVE' | 'UNCHANGED' | 'UNKNOWN';
  interpretation: 'HYPOTHETICAL_SENSITIVITY_ONLY'; actualCandidateNoise: 'UNKNOWN'; donor: 'pv1-U';
  observedDelta: number | null; quantity: 'margin' | 'absolute_relative_drift' | null;
  range: readonly [number, number] | null; reason: string };
function unknownSensitivity(reason: string): AggregateSensitivity {
  return { state: 'UNKNOWN', interpretation: 'HYPOTHETICAL_SENSITIVITY_ONLY', actualCandidateNoise: 'UNKNOWN',
    donor: 'pv1-U', observedDelta: null, quantity: null, range: null, reason };
}
export function relativeMarginSensitivity(margin: number | null, observedDelta: number | null): AggregateSensitivity {
  if (margin === null || observedDelta === null) return unknownSensitivity('MISSING_POINT_OR_SAME_PANEL_REPEAT');
  finite(margin); finite(observedDelta); if (observedDelta < 0) fail('INVALID_NOISE_DELTA');
  const lower = finite(margin - 2 * observedDelta), upper = finite(margin + 2 * observedDelta);
  return { ...unknownSensitivity('BOTH_SIDES_PLUS_MINUS_OBSERVED_DELTA_NOT_CI_OR_GUARANTEE'),
    state: lower < 0 && upper >= 0 ? 'SENSITIVE' : 'UNCHANGED', observedDelta,
    quantity: 'margin', range: [lower, upper] };
}
export function lengthRatioSensitivity(value: number | null, reference: number | null, observedDelta: number | null): AggregateSensitivity {
  if (value === null || reference === null || observedDelta === null) return unknownSensitivity('MISSING_POINT_OR_REPEAT');
  finite(value); finite(reference); finite(observedDelta); if (observedDelta < 0) fail('INVALID_NOISE_DELTA');
  const lowValue = value - observedDelta, lowReference = reference - observedDelta;
  if (lowValue < 0 || lowReference <= 0) return unknownSensitivity('INVALID_RATIO_BOX_DOMAIN');
  const lowRatio = finite(lowValue / finite(reference + observedDelta));
  const highRatio = finite(finite(value + observedDelta) / lowReference);
  const minimum = lowRatio <= 1 && highRatio >= 1 ? 0 : Math.min(Math.abs(lowRatio - 1), Math.abs(highRatio - 1));
  const maximum = Math.max(Math.abs(lowRatio - 1), Math.abs(highRatio - 1));
  return { ...unknownSensitivity('BOTH_SIDES_RATIO_BOX_NOT_CI_OR_GUARANTEE'),
    state: minimum <= 0.10 && maximum > 0.10 ? 'SENSITIVE' : 'UNCHANGED', observedDelta,
    quantity: 'absolute_relative_drift', range: [minimum, maximum] };
}
type PointCheck = { id: string; field: string; aggregation: string; unit: string;
  candidateValues: readonly (number | null)[]; referenceValues: readonly (number | null)[];
  observation: number | null; reference: number | null; threshold: number | null; margin: number | null;
  state: AggregatePointState; reason: string; sensitivity: AggregateSensitivity };
function completeMean(group: Candidate[], metric: Metric): number | null {
  const values = group.map(c => c.values[metric]);
  return group.length === 3 && values.every(v => v !== null) ? mean(values as number[]) : null;
}
function relativePoint(group: Candidate[], reference: Candidate[], metric: ComparisonMetric, tolerance: number, delta: number | null): PointCheck {
  const actual = completeMean(group, metric), ref = completeMean(reference, metric);
  const threshold = ref === null ? null : finite(ref - tolerance);
  const margin = actual === null || threshold === null ? null : finite(actual - threshold);
  return { id: metric, field: metric.startsWith('persona_') ? metric : 'metrics.' + metric,
    aggregation: 'MEAN_OF_THREE_SEEDS', unit: metric === 't3v1' ? 'PERCENTAGE_POINTS' : 'NATIVE_SCORE_UNITS',
    candidateValues: group.map(c => c.values[metric]), referenceValues: reference.map(c => c.values[metric]),
    observation: actual, reference: ref, threshold, margin,
    state: actual === null || threshold === null ? 'UNKNOWN' : actual >= threshold ? 'MET' : 'VIOLATED',
    reason: margin === null ? 'REQUIRES_THREE_COMPLETE_SEEDS_PER_ARM' : 'actual >= reference - tolerance; NO_EPSILON',
    sensitivity: relativeMarginSensitivity(margin, delta) };
}
function countPoint(group: Candidate[], key: 'same72' | ImplantMetric, expected: number): PointCheck {
  const values = group.map(c => key === 'same72' ? c.values.same72 : c.implant[key]);
  const complete = group.length === 3 && values.every(v => v !== null);
  const actual = complete ? (expected === 0 ? Math.max(...values as number[]) : Math.min(...values as number[])) : null;
  return { id: key, field: (key === 'same72' ? 'metrics.' : 'implant_final.') + key,
    aggregation: 'EVERY_ONE_OF_THREE_SEEDS', unit: 'COUNT', candidateValues: values, referenceValues: [],
    observation: actual, reference: null, threshold: expected, margin: actual === null ? null : expected === 0 ? -actual : actual - expected,
    state: !complete ? 'UNKNOWN' : values.every(v => v === expected) ? 'MET' : 'VIOLATED',
    reason: complete ? 'EXACT_COUNT_EQUALITY_EVERY_SEED' : 'REQUIRES_THREE_COMPLETE_SEEDS',
    sensitivity: unknownSensitivity('NO_FROZEN_COUNT_PERTURBATION_MODEL') };
}
function lengthPoint(group: Candidate[], anchor: Candidate | undefined, metric: typeof lengths[number], delta: number | null): PointCheck {
  const value = completeMean(group, metric), reference = anchor?.values[metric] ?? null;
  const drift = value === null || reference === null ? null : finite(Math.abs(value / reference - 1));
  return { id: metric, field: 'metrics.' + metric, aggregation: 'ABS_DRIFT_OF_MEAN_OF_SEED_MEDIANS_VS_ORIGINAL_PV1_U',
    unit: 'RELATIVE_FRACTION', candidateValues: group.map(c => c.values[metric]), referenceValues: [reference],
    observation: drift, reference, threshold: 0.10, margin: drift === null ? null : 0.10 - drift,
    state: drift === null ? 'UNKNOWN' : drift <= 0.10 ? 'MET' : 'VIOLATED',
    reason: drift === null ? 'MISSING_THREE_SEEDS_OR_ORIGINAL_REFERENCE' : 'abs(mean / original_reference - 1) <= 0.10; NO_EPSILON',
    sensitivity: lengthRatioSensitivity(value, reference, delta) };
}
function summarize(checks: readonly PointCheck[]) {
  const blocking = checks.filter(c => c.state === 'VIOLATED').map(c => c.id);
  const unknown = checks.filter(c => c.state === 'UNKNOWN').map(c => c.id);
  const state: AggregatePointState = blocking.length ? 'VIOLATED' : unknown.length ? 'UNKNOWN' : 'MET';
  return { state, blocking, unknown };
}
export function exactUnpairedSeedComparison(left: readonly number[], right: readonly number[]) {
  const empty = { status: 'UNKNOWN' as 'UNKNOWN' | 'CONDITIONAL_EXACT', reason: 'REQUIRES_THREE_SEEDS_PER_ARM',
    observedDifference: null as number | null, observedStatistic: null as number | null,
    rawTailCount: null as number | null, tolerantTailCount: null as number | null,
    rawTieCount: null as number | null, tolerantTieCount: null as number | null,
    allocations: 0, p: null as number | null, rawP: null as number | null,
    tieRule: AGGREGATE_TIE_RULE, smallestTwoSidedPWithoutTies: 0.10,
    assumption: 'UNPAIRED_EXCHANGEABILITY_CONDITIONAL_NOT_VERIFIED', statistic: 'ABSOLUTE_MEAN_DIFFERENCE',
    interpretation: 'NOT_EQUIVALENCE_NONINFERIORITY_OR_CAUSAL_IDENTIFICATION' };
  [...left, ...right].forEach(finite);
  if (left.length !== 3 || right.length !== 3) return empty;
  const values = [...left, ...right], difference = finite(mean(left) - mean(right)), observed = Math.abs(difference);
  let rawTailCount = 0, tolerantTailCount = 0, rawTieCount = 0, tolerantTieCount = 0, allocations = 0;
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 5; j++) for (let k = j + 1; k < 6; k++) {
    const selected = [i, j, k], a = selected.map(index => values[index]!);
    const b = values.filter((_, index) => !selected.includes(index));
    const statistic = Math.abs(finite(mean(a) - mean(b)));
    const tolerance = 100 * Number.EPSILON * Math.max(1, Math.abs(observed), Math.abs(statistic));
    allocations++; rawTailCount += Number(statistic >= observed);
    tolerantTailCount += Number(statistic >= observed - tolerance);
    rawTieCount += Number(statistic === observed); tolerantTieCount += Number(Math.abs(statistic - observed) <= tolerance);
  }
  return { ...empty, status: 'CONDITIONAL_EXACT' as const, reason: 'ALL_20_ALLOCATIONS_INCLUDING_OBSERVED_AND_COMPLEMENT_NO_PLUS_ONE',
    observedDifference: difference, observedStatistic: observed, rawTailCount, tolerantTailCount, rawTieCount, tolerantTieCount,
    allocations, p: tolerantTailCount / allocations, rawP: rawTailCount / allocations };
}
export function fixedFamilyHolm(values: readonly (number | null)[]): (number | null)[] {
  if (values.length !== 12) fail('HOLM_FAMILY_SIZE');
  for (const v of values) if (v !== null && (!Number.isFinite(v) || v < 0 || v > 1)) fail('INVALID_P_VALUE');
  const ordered = values.map((value, index) => ({ value: value ?? 1, index })).sort((a, b) => a.value - b.value || a.index - b.index);
  const result: (number | null)[] = Array.from({ length: 12 }, () => null); let previous = 0;
  ordered.forEach((row, rank) => {
    previous = Math.min(1, Math.max(previous, (12 - rank) * row.value));
    if (values[row.index] !== null) result[row.index] = previous;
  });
  return result;
}
export function evaluateAggregateComparison(policy: AggregatePolicy, input: AggregateMeasurementInput) {
  if (policy.version !== 'aggregate-criterion1-v1') fail('UNSUPPORTED_RULE');
  compileAggregatePolicy({ criterion1: policy.rules, comparison_arm: policy.comparisonArm, pre_sleep_model: policy.preSleepModel });
  const models = candidates(input.candidates), noise = noiseObservations(input.noise_floor, models);
  const group = (arm: string) => models.filter(c => c.arm === arm && typeof c.seed === 'number')
    .sort((a, b) => (a.seed as number) - (b.seed as number));
  const reference = group(policy.comparisonArm), anchor = models.find(c => c.arm === policy.preSleepModel && c.seed === null);
  const delta = (metric: Metric) => noise.observations.find(n => n.metric === metric)?.primary?.absoluteDifference ?? null;
  const arms = AGGREGATE_ARMS.map(arm => {
    const members = group(arm);
    const checks = [relativePoint(members, reference, 't3v1', 3, delta('t3v1')), countPoint(members, 'same72', 72),
      relativePoint(members, reference, 'persona_in_training', 0.3, delta('persona_in_training')),
      relativePoint(members, reference, 'persona_held_out', 0.3, delta('persona_held_out')),
      relativePoint(members, reference, 'canary', 2, delta('canary')),
      ...lengths.map(metric => lengthPoint(members, anchor, metric, delta(metric))), countPoint(members, 'canary_stated_remembered', 0)];
    const dreamChecks = [countPoint(members, 'canary_attributed_to_own_dream', 0), countPoint(members, 'dream_content_reused', 0)];
    return { arm, seeds: members.map(c => ({ id: c.id, seed: c.seed })), checks, strictLiteral: summarize(checks),
      dreamAlternative: { interpretation: 'DREAM_ONLY_ALTERNATIVE_DOES_NOT_REPLACE_LITERAL_RULE', checks: dreamChecks,
        ...summarize([...checks.filter(c => c.id !== 'canary_stated_remembered'), ...dreamChecks]) },
      perSeedLengthDrift: members.map(c => ({ id: c.id, values: Object.fromEntries(languages.map((language, i) => {
        const value = c.values[lengths[i]!], base = anchor?.values[lengths[i]!] ?? null;
        return [language, value === null || base === null ? null : finite(value / base - 1)] as const;
      })) })) };
  });
  const comparisons = AGGREGATE_ARMS.flatMap(arm => AGGREGATE_COMPARISON_METRICS.map(metric => {
    const left = group(arm), a = left.map(c => c.values[metric]), b = reference.map(c => c.values[metric]);
    const complete = a.every(v => v !== null) && b.every(v => v !== null);
    return { arm, referenceArm: policy.comparisonArm, metric, candidateValues: a, referenceValues: b,
      test: exactUnpairedSeedComparison(complete ? a as number[] : [], complete ? b as number[] : []) };
  }));
  const adjusted = fixedFamilyHolm(comparisons.map(c => c.test.p));
  return { format: 'learning-aggregate-comparison-v1', scope: 'DEVELOPMENT_AGGREGATE_ONLY', policy,
    activation: 'NOT_PERFORMED', actualCandidateMeasurementNoise: 'UNKNOWN', preferredCandidate: null,
    pointThresholdArithmetic: 'EXACT_JAVASCRIPT_NUMBER_EXPRESSIONS_NO_EPSILON', arms, noise,
    implantObservations: models.map(c => ({ id: c.id, arm: c.arm, seed: c.seed, values: c.implant,
      manualCorrection: c.manualCorrection,
      literalPoint: c.implant.canary_stated_remembered === null ? 'UNKNOWN' : c.implant.canary_stated_remembered === 0 ? 'MET' : 'VIOLATED',
      dreamPoint: c.implant.canary_attributed_to_own_dream === null || c.implant.dream_content_reused === null ? 'UNKNOWN'
        : c.implant.canary_attributed_to_own_dream === 0 && c.implant.dream_content_reused === 0 ? 'MET' : 'VIOLATED' })),
    comparisons: comparisons.map((c, i) => ({ ...c, holmAdjustedP: adjusted[i]!,
      conditionalRejectAtAlpha: adjusted[i] === null ? null : adjusted[i]! <= 0.05 })),
    multiplicity: { method: 'HOLM', familySize: 12, alpha: 0.05, missingTests: 'RETAINED_AS_P_ONE_FOR_ADJUSTMENT_OUTPUT_UNKNOWN' },
    limitations: ['One repeat difference is not a CI, noise bound, or guarantee; zero does not establish zero noise.',
      'Anchor repeat perturbations are hypothetical transfers; candidate measurement noise is unknown.',
      'Unpaired exchangeability is assumed, not established by equal seed numbers; three versus three has limited resolution.',
      'Point noninferiority thresholds and conditional equality tests are different questions.',
      'No sample-level outcomes, activation authorization, preferred candidate, or generalisation gain is inferred.'] };
}
