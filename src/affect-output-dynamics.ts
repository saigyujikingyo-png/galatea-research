/** Shared numeric kernel for the native private wrappers and finite feature-frame benchmarks.
 * These functions confer no source, Body, lifecycle, disclosure or expression authority. */
import { affectArray, affectInvalid } from './affect-feature-contract.ts';

export const AFFECT_SHADOW_MAPPING = Object.freeze({
  version: 'affect-prediction-shadow-map-v2', semantics: 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS',
  pressureSlots: Object.freeze([0, 1, 9, 13, 15]), valenceSlots: Object.freeze([5, 11]),
  pressureMaskRequiredSlots: Object.freeze([0, 1]), pressureNormalization: 'INCLUDED_TERMS_MEAN',
  uncertaintySlot: 12, engagementSlots: Object.freeze([2, 3]), noveltySlot: 8,
});
export type AffectSmoothedModulation = Readonly<{
  explorationTemperature: number; proactiveThreshold: number; restBias: number;
  verbosity: number; riskAversion: number;
}>;
export type AffectSmoothedMotives = Readonly<{ affiliation: number; withdrawal: number }>;
export type AffectOutputTarget = Readonly<{ modulation: AffectSmoothedModulation; motives: AffectSmoothedMotives }>;
export const AFFECT_OUTPUT_SLEW_POLICY = Object.freeze({
  version: 'affect-output-slew-v2', semantics: 'ENGINEERED_SLEW_NOT_EXPRESSION_PERMISSION',
  maxChangePerSecond: 0.1, maxChangePerRead: 0.2,
  boundAppliesTo: 'CONTINUOUS_VALID_SAME_GENERATION',
  neutral: Object.freeze({
    modulation: Object.freeze({ explorationTemperature: 0.5, proactiveThreshold: 0.5, restBias: 0.5,
      verbosity: 0.5, riskAversion: 0.5 }),
    motives: Object.freeze({ affiliation: 0.5, withdrawal: 0.5 }),
  }),
});
export const AFFECT_OUTPUT_CENTER: readonly number[] = Object.freeze(Array<number>(7).fill(0.5));
const clip = (value: number) => Math.max(0, Math.min(1, value));
const invalid = (): never => affectInvalid('AFFECT_OUTPUT_DYNAMICS_INVALID');

/** C's mask-v2 mapping. Missing Body predictions never contribute to pressure; the three non-Body
 * predictions keep their original engineered mapping. A masked prediction need not itself equal zero. */
export function mapAffectOutputTarget(predictions: readonly number[], observedMask: readonly boolean[]): AffectOutputTarget {
  const p = affectArray(predictions, 16, 16), mask = affectArray(observedMask, 16, 16);
  for (let i = 0; i < 16; i++) {
    const value = p[i];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < (i === 5 || i === 11 ? -1 : 0)
      || value > 1 || typeof mask[i] !== 'boolean') invalid();
  }
  const values = p as readonly number[];
  const pressureSlots = AFFECT_SHADOW_MAPPING.pressureSlots.filter(slot =>
    !AFFECT_SHADOW_MAPPING.pressureMaskRequiredSlots.includes(slot) || mask[slot] === true);
  const pressure = pressureSlots.reduce((sum, slot) => sum + values[slot]!, 0) / pressureSlots.length;
  const valence = (values[5]! + values[11]!) / 2, uncertainty = values[12]!, engagement = values[2]! - values[3]!;
  return Object.freeze({ modulation: Object.freeze({
    explorationTemperature: clip(0.5 + 0.25 * values[8]! - 0.25 * pressure - 0.25 * uncertainty),
    proactiveThreshold: clip(0.5 + 0.25 * pressure + 0.25 * uncertainty - 0.125 * engagement),
    restBias: clip(pressure), verbosity: clip(0.5 - 0.25 * pressure + 0.125 * valence),
    riskAversion: clip(0.5 + 0.25 * uncertainty + 0.25 * pressure),
  }), motives: Object.freeze({ affiliation: clip(0.5 + 0.25 * engagement + 0.25 * valence),
    withdrawal: clip(0.5 + 0.25 * pressure - 0.25 * engagement) }) });
}

/** N's cap-v2 step, in fixed order: exploration, proactive, rest, verbosity, risk, affiliation, withdrawal.
 * Move towards the PREVIOUS observed target for this elapsed interval. A newly read target is held by
 * the caller only after this step. No endpoint padding, threshold tuning, clock or reset behavior is added. */
export function advanceAffectOutput(previous: readonly number[], previousTarget: readonly number[], elapsedMs: number): readonly number[] {
  const values = affectArray(previous, 7, 7), target = affectArray(previousTarget, 7, 7);
  if (typeof elapsedMs !== 'number' || !Number.isFinite(elapsedMs) || elapsedMs < 0 || elapsedMs > Number.MAX_SAFE_INTEGER) invalid();
  for (const value of [...values, ...target])
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) invalid();
  const allowance = Math.min(elapsedMs / 1000 * AFFECT_OUTPUT_SLEW_POLICY.maxChangePerSecond,
    AFFECT_OUTPUT_SLEW_POLICY.maxChangePerRead);
  const heldTarget = target as readonly number[];
  return Object.freeze((values as readonly number[]).map((value, index) => {
    const distance = heldTarget[index]! - value;
    if (Math.abs(distance) <= allowance) return heldTarget[index]!;
    const next = value + Math.sign(distance) * allowance;
    // Same rounding guard as the native cap-v2 implementation.
    return Math.abs(next - value) <= allowance ? next
      : value + Math.sign(distance) * Math.max(0, allowance - Number.EPSILON);
  }));
}
