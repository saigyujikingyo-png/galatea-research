/** Real-time acoustic adaptation. The sensory owner supplies a fresh measured contour
 * and drive. The three traces refer to falling, level and rising sound, not words. */
export const AFFECT_RECOVERY_TIMING = Object.freeze({
  levelMs: 1800, moodMs: 8000, buildMs: 900, recoverMs: 6000, maxHoldMs: 1000,
  moodDepth: 0.15, attenuation: 0.70,
});

type Triple = readonly [number, number, number];

export type AffectStimulusSample = Readonly<{
  sourceEpoch: string;
  sampleSeq: number;
  validUntilMs: number;
  contour: number;
  drive: number;
  reflex: boolean;
}>;

export type AffectStimulusRecoveryState = Readonly<{
  baseline: number;
  atMs: number;
  sourceEpoch: string;
  highSeq: number;
  excess: number;
  mood: number;
  traces: Triple;
  held: AffectStimulusSample | null;
}>;

export type AffectStimulusRecoveryStatus =
  'NEW' | 'ADVANCED' | 'DUPLICATE' | 'STALE' | 'WRONG_EPOCH' | 'EXPIRED';

export type AffectStimulusRecoveryUpdate = Readonly<{
  state: AffectStimulusRecoveryState;
  gain: number;
  level: number;
  status: AffectStimulusRecoveryStatus;
}>;

const timing = AFFECT_RECOVERY_TIMING;
const zero: Triple = Object.freeze([0, 0, 0]);
const unitSigned = (value: number) => Number.isFinite(value) && Math.abs(value) <= 1;
const time = (value: number) => Number.isFinite(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER;
const freezeTriple = (v: [number, number, number]): Triple => Object.freeze(v);

function contourWeights(contour: number): Triple {
  return [Math.max(0, -contour), 1 - Math.abs(contour), Math.max(0, contour)];
}

export function createStimulusRecovery(baseline: number, atMs: number, sourceEpoch: string): AffectStimulusRecoveryState {
  if (!unitSigned(baseline) || !time(atMs) || typeof sourceEpoch !== 'string' || !sourceEpoch.trim()) {
    throw Error('Invalid stimulus recovery baseline, time or source epoch');
  }
  return Object.freeze({ baseline, atMs, sourceEpoch, highSeq: -1, excess: 0, mood: 0, traces: zero, held: null });
}

/** Exact response of a first-order filter to exp(-inputRate*t) over one interval. */
function filteredExponential(inputRate: number, outputRate: number, elapsed: number): number {
  if (inputRate === 0) return -Math.expm1(-outputRate * elapsed);
  const gap = Math.abs(outputRate - inputRate);
  if (gap === 0) return outputRate * elapsed * Math.exp(-outputRate * elapsed);
  return outputRate * Math.exp(-Math.min(inputRate, outputRate) * elapsed) * -Math.expm1(-gap * elapsed) / gap;
}

function gainAt(state: AffectStimulusRecoveryState): number {
  const sample = state.held;
  if (!sample || sample.drive === 0 || sample.reflex) return 1;
  const weights = contourWeights(sample.contour);
  const familiarity = weights.reduce((sum, weight, i) => sum + weight * state.traces[i]!, 0);
  return (1 + timing.moodDepth * state.mood) * (1 - timing.attenuation * familiarity);
}

/** During a held input the mood and each trace are a constant plus one exponential.
 * Their product can be integrated exactly, so extra queries cannot change the trajectory. */
function evolve(state: AffectStimulusRecoveryState, end: number): AffectStimulusRecoveryState {
  const elapsed = end - state.atMs;
  if (elapsed === 0) return state;
  const sample = state.held;
  const drive = sample?.drive ?? 0;
  const weights = sample && !sample.reflex ? contourWeights(sample.contour) : zero;
  const levelRate = 1 / timing.levelMs;
  const moodRate = 1 / timing.moodMs;
  const moodConstant = 1 + timing.moodDepth * drive;
  const moodTransient = timing.moodDepth * (state.mood - drive);
  const traces: [number, number, number] = [0, 0, 0];
  let habituationConstant = 1;
  let transientResponse = 0;

  for (let i = 0; i < traces.length; i++) {
    const w = weights[i]!;
    const buildRate = w * Math.abs(drive) / timing.buildMs;
    const rate = buildRate + 1 / timing.recoverMs;
    const equilibrium = buildRate / rate;
    const previous = state.traces[i]!;
    const difference = previous - equilibrium;
    traces[i] = previous + (equilibrium - previous) * -Math.expm1(-rate * elapsed);
    habituationConstant -= timing.attenuation * w * equilibrium;
    if (w !== 0 && difference !== 0) {
      const component = -timing.attenuation * w * difference;
      transientResponse += component * (
        moodConstant * filteredExponential(rate, levelRate, elapsed)
        + moodTransient * filteredExponential(rate + moodRate, levelRate, elapsed)
      );
    }
  }

  // A reflex has unit gain even if this same contour has been heard all day.
  const fixedResponse = filteredExponential(0, levelRate, elapsed);
  const response = sample?.reflex ? fixedResponse : habituationConstant * (
    moodConstant * fixedResponse + moodTransient * filteredExponential(moodRate, levelRate, elapsed)
  ) + transientResponse;
  const headroom = (1 - Math.sign(drive) * state.baseline) / (1 + timing.moodDepth);
  const excess = state.excess * Math.exp(-levelRate * elapsed) + drive * headroom * response;
  const mood = state.mood + (drive - state.mood) * -Math.expm1(-moodRate * elapsed);
  return { ...state, atMs: end, excess, mood, traces: freezeTriple(traces) };
}

function until(state: AffectStimulusRecoveryState, atMs: number): AffectStimulusRecoveryState {
  const expiry = state.held?.validUntilMs;
  if (expiry !== undefined && expiry <= atMs) {
    const ended = evolve(state, expiry);
    return evolve({ ...ended, held: null }, atMs);
  }
  return evolve(state, atMs);
}

function result(state: AffectStimulusRecoveryState, status: AffectStimulusRecoveryStatus): AffectStimulusRecoveryUpdate {
  return Object.freeze({ state: Object.freeze(state), gain: gainAt(state), level: state.baseline + state.excess, status });
}

/** Sample validity and the accept time are in the owner's one monotonic clock.
 * Advance the previous held observation first. A new sample has no effect on its own past.
 * Only NEW provides a multiplier for a newly accepted reading. ADVANCED is a passive read. */
export function advanceStimulusRecovery(previous: AffectStimulusRecoveryState, atMs: number,
  sample?: AffectStimulusSample | null): AffectStimulusRecoveryUpdate {
  if (!time(atMs)) throw Error('Invalid recovery time');
  if (atMs < previous.atMs) return result(previous, 'STALE');
  const state = until(previous, atMs);
  if (sample == null) return result(state, 'ADVANCED');
  if (sample.sourceEpoch !== state.sourceEpoch) return result(state, 'WRONG_EPOCH');
  if (!Number.isSafeInteger(sample.sampleSeq) || sample.sampleSeq < 0) throw Error('Invalid recovery sequence');
  if (sample.sampleSeq <= state.highSeq) return result(state, sample.sampleSeq === state.highSeq ? 'DUPLICATE' : 'STALE');
  if (!time(sample.validUntilMs) || !unitSigned(sample.contour) || !unitSigned(sample.drive)
    || typeof sample.reflex !== 'boolean') throw Error('Invalid acoustic observation');
  if (sample.validUntilMs <= atMs) return result({ ...state, highSeq: sample.sampleSeq }, 'EXPIRED');

  const held = Object.freeze({ ...sample, validUntilMs: Math.min(sample.validUntilMs, atMs + timing.maxHoldMs) });
  return result({ ...state, highSeq: sample.sampleSeq, held }, 'NEW');
}
