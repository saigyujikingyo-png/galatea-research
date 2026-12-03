/** Pure bounded numerical policy and dev-only fit. No Host, I/O, clocks, RNG state or execution. */
import { isProxy } from 'node:util/types';
import { copyDecisionV4, DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionCandidate, DecisionOption, DecisionV4, DecisionVector } from './cognitive-decision-codec.ts';
import type { Modulation } from './cognitive-loop-contracts.ts';
import { wellFormed } from './live-choice-wire.ts';

export const DECISION_FEATURES = Object.freeze(['explorationTemperature', 'proactiveThreshold', 'restBias',
  'verbosity', 'riskAversion'] as const);
export type DecisionModulation = Readonly<Pick<Modulation, typeof DECISION_FEATURES[number]>>;
export type DecisionMask = Readonly<Record<DecisionOption, boolean>>;
export type DecisionWeights = Readonly<Record<DecisionOption, readonly [number, number, number, number, number]>>;
export type DecisionPolicyParameters = Readonly<{ weights: DecisionWeights; temperatureBase: number; temperatureSlope: number;
  selection?: 'sample' | 'top' }>;
export const DECISION_POLICY_LIMITS = Object.freeze({ weight: 1, bias: 0.5, opportunityWeight: 0.25,
  temperatureMin: 0.7, temperatureMax: 1.3, temperatureSlopeMax: 0.6,
  maxSamples: 2048, maxEpochs: 512, minLearningRate: 0.00001, maxLearningRate: 0.25, l2: 0.001 });

type MutableWeights = Record<DecisionOption, [number, number, number, number, number]>;
function zeroWeights(): MutableWeights { return Object.fromEntries(DECISION_OPTIONS.map(o => [o, [0, 0, 0, 0, 0]])) as MutableWeights; }
function freezeParameters(weights: MutableWeights, temperatureBase: number, temperatureSlope: number,
  selection?: DecisionPolicyParameters['selection']): DecisionPolicyParameters {
  for (const option of DECISION_OPTIONS) Object.freeze(weights[option]);
  return Object.freeze({ weights: Object.freeze(weights), temperatureBase, temperatureSlope,
    ...(selection === undefined ? {} : { selection }) });
}
export const MODEL_ONLY_DECISION_POLICY = freezeParameters(zeroWeights(), 1, 0);
export const FIXED_DECISION_POLICY = freezeParameters({
  THINK: [0, 0, 0, 0, 0], RECALL: [0, 0, 0, 0, 0.25], SPEAK: [0, -0.5, -0.25, 0.5, -0.5],
  ASK: [0, 0, -0.25, 0.25, -0.25], ACT: [0, 0, -0.5, 0, -0.5], REST: [0, 0, 1, 0, 0],
  SILENT: [0, 0.5, 0.5, 0, 0],
}, 1, 0.6);

export type DecisionPolicyContext = Readonly<{
  decision: DecisionV4;
  mask: DecisionMask;
  modulation: DecisionModulation;
  initiative: boolean;
  opportunityUtilities?: DecisionVector;
}>;
export type SelectDecisionInput = DecisionPolicyContext & Readonly<{ seed: number; parameters?: DecisionPolicyParameters }>;
type Distribution = Readonly<{ probabilities: DecisionVector; effectiveMask: DecisionMask;
  biases: DecisionVector; temperature: number }>;
export type DecisionSelection = Distribution & (
  Readonly<{ status: 'SELECTED'; selected: DecisionCandidate; draw: number; selection?: 'SAMPLED'; tied?: readonly [] }>
  | Readonly<{ status: 'SELECTED'; selected: DecisionCandidate; draw: number | null; selection: 'TOP'; tied: readonly DecisionOption[] }>
  | Readonly<{ status: 'NO_SELECTION'; selected: null; draw: null; selection?: never; tied?: never }>
  | Readonly<{ status: 'NO_SELECTION'; selected: null; draw: null; selection: 'TOP'; tied: readonly DecisionOption[] }>
);
export type DecisionPolicySample = DecisionPolicyContext & Readonly<{
  acceptable: readonly DecisionOption[];
  family?: string;
  language?: 'zh' | 'en' | 'ja';
}>;
export type FitDecisionPolicyOptions = Readonly<{ epochs?: number; learningRate?: number; initialParameters?: DecisionPolicyParameters }>;
export type FitDecisionPolicyResult = Readonly<{
  parameters: DecisionPolicyParameters;
  diagnostics: Readonly<{ samples: number; families: number | null; epochs: number; learningRate: number;
    beforeLoss: number; afterLoss: number; beforeObjective: number; afterObjective: number;
    weightL2Delta: number; maxAbsWeightDelta: number; temperatureBaseDelta: number; temperatureSlopeDelta: number }>;
}>;

const INVALID = 'DECISION_POLICY_INVALID_INPUT';
function reject(code = INVALID): never { throw new Error(code); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)) reject();
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) reject();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (keys.length < required.length || keys.length > required.length + optional.length) reject();
  const copy = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    if (typeof key !== 'string' || (!required.includes(key) && !optional.includes(key))) reject();
    const d = descriptors[key]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) reject();
    copy[key] = d.value;
  }
  if (!required.every(key => Object.hasOwn(copy, key))) reject();
  return copy;
}
function finite(value: unknown, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) reject();
  return value;
}
function integer(value: unknown, min: number, max: number): number {
  const n = finite(value, min, max);
  if (!Number.isSafeInteger(n)) reject();
  return n;
}
function array(value: unknown, min: number, max: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value)) reject();
  const length = integer(Object.getOwnPropertyDescriptor(value, 'length')?.value, min, max);
  const d = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(d).length !== length + 1) reject();
  const copy: unknown[] = [];
  for (let i = 0; i < length; i++) {
    const item = d[String(i)];
    if (item === undefined || !Object.hasOwn(item, 'value') || !item.enumerable) reject();
    copy.push(item.value);
  }
  return copy;
}
function vector(value: unknown, min: number, max: number): Record<DecisionOption, number> {
  const r = record(value, DECISION_OPTIONS), copy = {} as Record<DecisionOption, number>;
  for (const option of DECISION_OPTIONS) copy[option] = finite(r[option], min, max);
  return copy;
}
function parameters(value: unknown): DecisionPolicyParameters {
  const p = record(value, ['weights', 'temperatureBase', 'temperatureSlope'], ['selection']);
  if (Object.hasOwn(p, 'selection') && p.selection !== 'sample' && p.selection !== 'top') reject();
  const rows = record(p.weights, DECISION_OPTIONS), weights = zeroWeights();
  for (const option of DECISION_OPTIONS)
    weights[option] = array(rows[option], 5, 5).map(v => finite(v, -1, 1)) as MutableWeights[DecisionOption];
  return freezeParameters(weights, finite(p.temperatureBase, 0.7, 1.3), finite(p.temperatureSlope, 0, 0.6),
    p.selection as DecisionPolicyParameters['selection']);
}
type Prepared = { decision: DecisionV4; mask: Record<DecisionOption, boolean>; features: number[];
  utilities: Record<DecisionOption, number> };
const CONTEXT_KEYS = ['decision', 'mask', 'modulation', 'initiative'] as const;
function prepare(r: Record<string, unknown>): Prepared {
  const decision = copyDecisionV4(r.decision);
  if (decision === null || typeof r.initiative !== 'boolean') reject();
  const suppliedMask = record(r.mask, DECISION_OPTIONS), mask = {} as Record<DecisionOption, boolean>;
  for (const option of DECISION_OPTIONS) {
    if (typeof suppliedMask[option] !== 'boolean') reject();
    mask[option] = suppliedMask[option] && (option === 'REST' || option === 'SILENT' || Object.hasOwn(decision.payloads, option));
  }
  const m = record(r.modulation, DECISION_FEATURES);
  const features = DECISION_FEATURES.map(key => finite(m[key], 0, 1) - 0.5);
  if (!r.initiative) features[1] = 0;
  const utilities = r.opportunityUtilities === undefined ? vectorOf(0) : vector(r.opportunityUtilities, -1, 1);
  return { decision, mask, features, utilities };
}
function vectorOf(value: number): Record<DecisionOption, number> {
  return Object.fromEntries(DECISION_OPTIONS.map(option => [option, value])) as Record<DecisionOption, number>;
}
function clip(value: number, min: number, max: number): number { return Math.max(min, Math.min(max, value)); }
function distribution(context: Prepared, p: DecisionPolicyParameters) {
  const rawTemperature = p.temperatureBase + p.temperatureSlope * context.features[0]!;
  const temperature = clip(rawTemperature, 0.7, 1.3);
  const biases = vectorOf(0), rawBiases = vectorOf(0), scaled = vectorOf(0), exponents = vectorOf(0), probabilities = vectorOf(0);
  let maximum = -Infinity;
  for (const option of DECISION_OPTIONS) {
    rawBiases[option] = p.weights[option].reduce((sum, w, j) => sum + w * context.features[j]!, 0) + 0.25 * context.utilities[option];
    biases[option] = clip(rawBiases[option], -0.5, 0.5);
    scaled[option] = (context.decision.z[option] + biases[option]) / temperature;
    if (context.mask[option]) maximum = Math.max(maximum, scaled[option]);
  }
  let normalizer = 0;
  if (maximum !== -Infinity) {
    for (const option of DECISION_OPTIONS) if (context.mask[option]) {
      exponents[option] = Math.exp(scaled[option] - maximum); normalizer += exponents[option];
    }
    for (const option of DECISION_OPTIONS) probabilities[option] = exponents[option] / normalizer;
  }
  return { probabilities, biases, rawBiases, scaled, exponents, normalizer, temperature, rawTemperature };
}

/** One Mulberry32 mixing step from the supplied uint32; repeated calls do not enforce Host once-consumption. */
function drawFromSeed(seed: number): number {
  let value = (seed + 0x6d2b79f5) >>> 0;
  value = Math.imul(value ^ value >>> 15, value | 1);
  value ^= value + Math.imul(value ^ value >>> 7, value | 61);
  return ((value ^ value >>> 14) >>> 0) / 4294967296;
}
export function selectDecision(input: SelectDecisionInput): DecisionSelection {
  const r = record(input, [...CONTEXT_KEYS, 'seed'], ['parameters', 'opportunityUtilities']);
  const seed = integer(r.seed, 0, 0xffffffff), context = prepare(r);
  const p = parameters(r.parameters === undefined ? MODEL_ONLY_DECISION_POLICY : r.parameters), d = distribution(context, p);
  const common = { probabilities: Object.freeze(d.probabilities), effectiveMask: Object.freeze(context.mask),
    biases: Object.freeze(d.biases), temperature: d.temperature };
  if (d.normalizer === 0) {
    if (p.selection === 'top') return Object.freeze({ ...common, status: 'NO_SELECTION', selected: null, draw: null,
      selection: 'TOP', tied: Object.freeze([]) });
    return Object.freeze({ ...common, status: 'NO_SELECTION', selected: null, draw: null });
  }
  if (p.selection === 'top') {
    let maximum = -Infinity;
    const tied: DecisionOption[] = [];
    // Compare unrounded z+bias, not temperature-scaled or softmax-rounded values.
    // Canonical option order indexes an equal draw; it never supplies a fixed winner.
    for (const option of DECISION_OPTIONS) if (context.mask[option]) {
      const score = context.decision.z[option] + d.biases[option];
      if (score > maximum) { maximum = score; tied.length = 0; tied.push(option); }
      else if (score === maximum) tied.push(option);
    }
    const draw = tied.length === 1 ? null : drawFromSeed(seed);
    const selectedOption = tied[draw === null ? 0 : Math.floor(draw * tied.length)]!;
    const payload = selectedOption === 'REST' || selectedOption === 'SILENT' ? null : context.decision.payloads[selectedOption]!;
    const selected = Object.freeze({ option: selectedOption, payload }) as DecisionCandidate;
    return Object.freeze({ ...common, status: 'SELECTED', selected, draw, selection: 'TOP', tied: Object.freeze(tied) });
  }
  const draw = drawFromSeed(seed);
  let cumulative = 0, selectedOption: DecisionOption = 'SILENT';
  for (const option of DECISION_OPTIONS) if (context.mask[option]) {
    selectedOption = option; cumulative += d.probabilities[option];
    if (draw < cumulative) break;
  }
  // The final eligible interval absorbs floating-point summation error; this never resamples or enables an option.
  const payload = selectedOption === 'REST' || selectedOption === 'SILENT' ? null : context.decision.payloads[selectedOption]!;
  const selected = Object.freeze({ option: selectedOption, payload }) as DecisionCandidate;
  return Object.freeze({ ...common, status: 'SELECTED', selected, draw });
}

type FitSample = Prepared & { acceptable: Set<DecisionOption>; family: string | null; weight: number };
function sample(value: unknown): FitSample {
  const r = record(value, [...CONTEXT_KEYS, 'acceptable'], ['opportunityUtilities', 'family', 'language']);
  const context = prepare(r), labels = array(r.acceptable, 1, 7), acceptable = new Set<DecisionOption>();
  for (const label of labels) {
    if (typeof label !== 'string' || !DECISION_OPTIONS.includes(label as DecisionOption) || acceptable.has(label as DecisionOption)) reject();
    acceptable.add(label as DecisionOption);
  }
  if (!DECISION_OPTIONS.some(o => context.mask[o] && acceptable.has(o))) reject('DECISION_POLICY_NO_ACCEPTABLE_OPTION');
  let family: string | null = null;
  if (Object.hasOwn(r, 'family') || Object.hasOwn(r, 'language')) {
    if (typeof r.family !== 'string' || r.family.trim() === '' || r.family.length > 128 || !wellFormed(r.family)
      || /[\u0000-\u001f\u007f-\u009f]/u.test(r.family) || !['zh', 'en', 'ja'].includes(r.language as string)) reject();
    family = r.family;
  }
  return { ...context, acceptable, family, weight: 0 };
}
function penalty(p: DecisionPolicyParameters): number {
  let squared = (p.temperatureBase - 1) ** 2 + p.temperatureSlope ** 2;
  for (const option of DECISION_OPTIONS) for (const w of p.weights[option]) squared += w * w;
  return 0.5 * DECISION_POLICY_LIMITS.l2 * squared;
}
function loss(samples: readonly FitSample[], p: DecisionPolicyParameters): number {
  return samples.reduce((sum, s) => {
    const d = distribution(s, p);
    const accepted = DECISION_OPTIONS.reduce((total, o) => total + (s.acceptable.has(o) ? d.exponents[o] : 0), 0);
    return sum + s.weight * (Math.log(d.normalizer) - Math.log(accepted));
  }, 0);
}

/** Fixed full-batch projected gradient descent on dev labels, never engagement/reply-rate rewards. */
export function fitDecisionPolicy(devSamples: readonly DecisionPolicySample[], options: FitDecisionPolicyOptions = {}): FitDecisionPolicyResult {
  const config = record(options, [], ['epochs', 'learningRate', 'initialParameters']);
  const epochs = integer(config.epochs === undefined ? 128 : config.epochs, 1, DECISION_POLICY_LIMITS.maxEpochs);
  const learningRate = finite(config.learningRate === undefined ? 0.1 : config.learningRate,
    DECISION_POLICY_LIMITS.minLearningRate, DECISION_POLICY_LIMITS.maxLearningRate);
  const initial = parameters(config.initialParameters === undefined ? MODEL_ONLY_DECISION_POLICY : config.initialParameters);
  const samples = array(devSamples, 1, DECISION_POLICY_LIMITS.maxSamples).map(sample);
  const familyCounts = new Map<string, number>();
  const grouped = samples[0]!.family !== null;
  for (const s of samples) {
    if ((s.family !== null) !== grouped) reject();
    if (s.family !== null) familyCounts.set(s.family, (familyCounts.get(s.family) ?? 0) + 1);
  }
  for (const s of samples) s.weight = s.family === null ? 1 / samples.length : 1 / (familyCounts.size * familyCounts.get(s.family)!);
  const beforeLoss = loss(samples, initial);
  let p = initial;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradient = zeroWeights();
    let baseGradient = 0, slopeGradient = 0;
    for (const s of samples) {
      const d = distribution(s, p);
      const accepted = DECISION_OPTIONS.reduce((sum, o) => sum + (s.acceptable.has(o) ? d.exponents[o] : 0), 0);
      let temperatureGradient = 0;
      for (const option of DECISION_OPTIONS) if (s.mask[option]) {
        const dq = d.probabilities[option] - (s.acceptable.has(option) ? d.exponents[option] / accepted : 0);
        if (d.rawBiases[option] > -0.5 && d.rawBiases[option] < 0.5)
          for (let j = 0; j < 5; j++) gradient[option][j]! += s.weight * dq * s.features[j]! / d.temperature;
        temperatureGradient -= dq * d.scaled[option] / d.temperature;
      }
      // At either exact clip boundary, use the specified zero subgradient, with no fabricated update.
      if (d.rawTemperature > 0.7 && d.rawTemperature < 1.3) {
        baseGradient += s.weight * temperatureGradient;
        slopeGradient += s.weight * temperatureGradient * s.features[0]!;
      }
    }
    const weights = zeroWeights(), l2 = DECISION_POLICY_LIMITS.l2;
    for (const option of DECISION_OPTIONS) for (let j = 0; j < 5; j++)
      weights[option][j] = clip(p.weights[option][j]! - learningRate * (gradient[option][j]! + l2 * p.weights[option][j]!), -1, 1);
    p = freezeParameters(weights, clip(p.temperatureBase - learningRate * (baseGradient + l2 * (p.temperatureBase - 1)), 0.7, 1.3),
      clip(p.temperatureSlope - learningRate * (slopeGradient + l2 * p.temperatureSlope), 0, 0.6), p.selection);
  }
  let squaredDelta = 0, maxAbsWeightDelta = 0;
  for (const option of DECISION_OPTIONS) for (let j = 0; j < 5; j++) {
    const delta = p.weights[option][j]! - initial.weights[option][j]!;
    squaredDelta += delta * delta; maxAbsWeightDelta = Math.max(maxAbsWeightDelta, Math.abs(delta));
  }
  const afterLoss = loss(samples, p);
  return Object.freeze({ parameters: p, diagnostics: Object.freeze({ samples: samples.length, families: grouped ? familyCounts.size : null,
    epochs, learningRate, beforeLoss, afterLoss, beforeObjective: beforeLoss + penalty(initial), afterObjective: afterLoss + penalty(p),
    weightL2Delta: Math.sqrt(squaredDelta), maxAbsWeightDelta,
    temperatureBaseDelta: p.temperatureBase - initial.temperatureBase, temperatureSlopeDelta: p.temperatureSlope - initial.temperatureSlope }) });
}
