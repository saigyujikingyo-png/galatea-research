import { LIVE_NETWORK_LIMITS, readLiveNetwork, startLiveNetwork } from './affect-live-network.ts';
import type { LiveNetworkEvent, LiveNetworkSession, LiveNetworkWeights } from './affect-live-network.ts';
import type { SpeechProsody } from './edge-percept-contract.ts';

export type ExpressionBasis = Readonly<{ addressed: readonly number[]; interrupted: readonly number[];
  cross: number; determinant: number; addressedNorm: number; interruptedNorm: number }>;

const dot = (left: readonly number[], right: readonly number[]) =>
  left.reduce((sum, value, i) => sum + value * right[i]!, 0);

/** Matched interventions on the loaded recurrent backbone. Each pair has identical
 * timing, prefix and number of updates. The second contrast changes one external
 * event to another. No human recording, text, model call or online update. */
export function fitExpressionDirections(weights: LiveNetworkWeights): ExpressionBasis | null {
  const engaged = Array<number>(weights.hidden).fill(0), interrupted = [...engaged];
  const prefixes: LiveNetworkEvent['kind'][] = ['own_speech', 'addressed', 'interrupted', 'not_found'];
  let pairs = 0;
  for (const kind of prefixes) for (const spacing of [350, 1500, 6000]) {
    const before = readLiveNetwork(weights, startLiveNetwork(weights, 0), spacing * 2,
      [{ kind, tMs: spacing }, { kind: 'own_speech', tMs: spacing * 2 }]).session;
    const end = spacing * 3;
    const activation = (event: LiveNetworkEvent['kind']) =>
      readLiveNetwork(weights, before, end, [{ kind: event, tMs: end }]).session;
    const a = activation('addressed'), b = activation('own_speech'), c = activation('interrupted');
    if ([a, b, c].some(s => s.mode !== 'live')) return null;
    for (let i = 0; i < weights.hidden; i++) {
      engaged[i] = engaged[i]! + a.hidden[i]! - b.hidden[i]!;
      interrupted[i] = interrupted[i]! + c.hidden[i]! - a.hidden[i]!;
    }
    pairs++;
  }
  const addressed = Object.freeze(engaged.map(v => v / pairs));
  const cut = Object.freeze(interrupted.map(v => v / pairs));
  const aa = dot(addressed, addressed), ii = dot(cut, cut), cross = dot(addressed, cut);
  // Unidentifiable directions must not yield arbitrarily large or reversed coordinates.
  const determinant = aa * ii - cross * cross;
  if (aa < 1e-10 || ii < 1e-10 || determinant < 1e-3 * aa * ii) return null;
  return Object.freeze({ addressed, interrupted: cut, cross, determinant, addressedNorm: aa, interruptedNorm: ii });
}

/** Signed two-direction coordinates relative to the native resting hidden state (zero).
 * Solving the Gram system accounts for the overlap of the two learned directions. */
export function expressionCoordinates(basis: ExpressionBasis, hidden: readonly number[]): readonly [number, number] {
  const a = dot(basis.addressed, hidden), i = dot(basis.interrupted, hidden);
  return [(basis.interruptedNorm * a - basis.cross * i) / basis.determinant,
    (basis.addressedNorm * i - basis.cross * a) / basis.determinant];
}

/** Short-lived, stimulus-specific familiarity. Only a real external event updates it.
 * Repeated equal inputs attenuate the expression; a change in the measured
 * stimulus, another event kind, or a pause restores sensitivity. */
export function createExpressionHabituation() {
  const seen = new Map<LiveNetworkEvent['kind'], { at: number; load: number; level: number }>();
  let gain = 1;
  return {
    observe(events: readonly LiveNetworkEvent[]): number {
      for (const e of events) {
        if (e.kind === 'own_speech') continue;
        const level = e.values?.arousal ?? e.values?.loud ?? 0;
        const old = seen.get(e.kind);
        const persistence = old ? Math.exp(-Math.max(0, e.tMs-old.at)/18000) *
          Math.exp(-2*Math.abs(level-old.level)) : 0;
        const prior = old ? old.load*persistence : 0;
        gain = .22 + .78/(1+prior);
        seen.set(e.kind,{at:e.tMs, load:Math.min(8,prior+1),level});
      }
      return gain;
    },
  };
}

export function readAffectExpression(basis: ExpressionBasis, session: LiveNetworkSession,
  atMs: number, familiarityGain = 1): SpeechProsody | undefined {
  if (session.mode !== 'live' || !Number.isFinite(atMs) || atMs < session.atMs) return undefined;
  const { holdMs, quietMs } = LIVE_NETWORK_LIMITS;
  const age = atMs - session.lastExternalMs;
  const gain = Math.min(1, Math.max(0, (quietMs - age) / (quietMs - holdMs)));
  if (gain === 0) return undefined;
  const [addressed, interrupted] = expressionCoordinates(basis, session.hidden);
  const a = Math.tanh(addressed) * gain * familiarityGain, i = Math.tanh(interrupted) * gain * familiarityGain;
  // These are bounded engineering choices for expression, not learned affect labels.
  const energy = .15 * a - .06 * i, rate = .06 * a - .14 * i;
  return Math.abs(energy) + Math.abs(rate) < 1e-6 ? undefined : Object.freeze({ energy, rate });
}
