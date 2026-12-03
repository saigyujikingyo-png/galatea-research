import type { DecisionOption } from './cognitive-decision-codec.ts';
import type { DecisionModulation } from './cognitive-decision-policy.ts';

/** Live affect state, version affect-live-v0.
 *
 * A corrected hand-set baseline, not a learned network: three values that rise on events and fall back to
 * zero, turned into the five modulation numbers of the decision policy. It exists so that real signals reach
 * the choice and are recorded; a learned kernel replaces it once one predicts the recorded streams better.
 *
 * - arousal: someone is speaking to her, or something just happened.
 * - pressure: she was just interrupted.
 * - doubt: something she did was refused or not delivered, or she tried to remember and found nothing.
 *
 * Each modulation number moves on one side of 0.5 only, by at most 0.2: rest bias and verbosity within 0.3 to
 * 0.5, risk aversion within 0.5 to 0.7. That is why a number changes by at most 0.2 between reads; the overall
 * 0.3 to 0.7 range, a span of 0.4, would not give that by itself. With FIXED_DECISION_POLICY weights this
 * readout moves the bias gap between two options by at most 0.30, so it can reorder two options only when
 * their scores are no more than 0.30 apart. At exactly 0.30 the two final scores are equal or differ by
 * rounding, and the policy's own tie rule decides; this file adds no threshold of its own. With integer scores
 * this means ties only; scores may also be fractional.
 * There is no valence, no mood and no Body input here, and nothing in this file is a claim about feeling.
 *
 * No clock, timer, I/O or model call. The caller supplies times on one monotonic clock and keeps the session.
 * Given a session made here, read, settle and fail never throw: a problem becomes a recorded fallback to
 * neutral numbers, so the affect path cannot refuse or delay an opportunity.
 *
 * How long a value stays near its ceiling is not judged here. A rule that timed it from one read to the next
 * would give the same events a different mode depending on how often the state is read. That check belongs to
 * the offline acceptance on fixed streams. */
export const LIVE_AFFECT_VERSION = 'affect-live-v0';
/** The ten behaviour constants: three time constants and seven steps. Hand-set, not calibrated. */
export const LIVE_AFFECT_DYNAMICS = Object.freeze({
  tauMs: Object.freeze({ arousal: 60_000, pressure: 120_000, doubt: 300_000 }),
  step: Object.freeze({ addressed: 0.3, partnerArousal: 0.5, startle: 0.6, interruptedArousal: 0.3,
    interruptedPressure: 0.5, failed: 0.4, notFound: 0.3 }),
});
/** Safety limits. `excursion` is how far a modulation number may move from 0.5, on its own side only. */
export const LIVE_AFFECT_LIMITS = Object.freeze({ excursion: 0.2, quietStreak: 3, cooldownMs: 180_000, rearms: 1, events: 256 });

export type LiveAffectState = Readonly<{ arousal: number; pressure: number; doubt: number }>;
/** `partner_arousal` carries the edge's fast arousal in [0, 1]; the other kinds carry nothing. */
export type LiveAffectEvent =
  | Readonly<{ kind: 'addressed' | 'startle' | 'interrupted' | 'failed' | 'not_found'; tMs: number }>
  | Readonly<{ kind: 'partner_arousal'; tMs: number; value: number }>;
export type LiveAffectFallbackReason = 'numeric' | 'quiet-streak';
export type LiveAffectSession = Readonly<{
  state: LiveAffectState;
  /** The time up to which the state has been advanced. */
  atMs: number;
  mode: 'live' | 'fallback';
  fallback: Readonly<{ reason: LiveAffectFallbackReason; sinceMs: number }> | null;
  /** True once the session has come back from a fallback; it comes back at most LIVE_AFFECT_LIMITS.rearms times. */
  rearmed: boolean;
  rearmsLeft: number;
  /** Rounds in a row in which the neutral choice was not quiet and the actual choice was REST or SILENT. */
  quietStreak: number;
}>;

const QUIET: readonly DecisionOption[] = ['REST', 'SILENT'];
const OPTIONS: readonly DecisionOption[] = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'];
const NEUTRAL_STATE: LiveAffectState = Object.freeze({ arousal: 0, pressure: 0, doubt: 0 });
export const LIVE_AFFECT_NEUTRAL_MODULATION: DecisionModulation = Object.freeze({ explorationTemperature: 0.5,
  proactiveThreshold: 0.5, restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 });
const time = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;
const unit = (value: unknown): value is number => typeof value === 'number' && value >= 0 && value <= 1;

export function startLiveAffect(atMs: number): LiveAffectSession {
  if (!time(atMs)) throw new Error('LIVE_AFFECT_INPUT');
  return Object.freeze({ state: NEUTRAL_STATE, atMs, mode: 'live', fallback: null, rearmed: false,
    rearmsLeft: LIVE_AFFECT_LIMITS.rearms, quietStreak: 0 });
}

function toFallback(session: LiveAffectSession, reason: LiveAffectFallbackReason, atMs: number): LiveAffectSession {
  return Object.freeze({ ...session, state: NEUTRAL_STATE, atMs, mode: 'fallback', fallback: Object.freeze({ reason, sinceMs: atMs }),
    quietStreak: 0 });
}
/** For the caller's catch block: anything in the affect path failed, so this round uses neutral numbers. */
export function failLiveAffect(session: LiveAffectSession, atMs: number): LiveAffectSession {
  return session.mode === 'fallback' ? session : toFallback(session, 'numeric', time(atMs) ? Math.max(atMs, session.atMs) : session.atMs);
}

function advance(state: LiveAffectState, fromMs: number, toMs: number, events: readonly LiveAffectEvent[]): LiveAffectState | null {
  if (!Array.isArray(events) || events.length > LIVE_AFFECT_LIMITS.events) return null;
  const { tauMs, step } = LIVE_AFFECT_DYNAMICS;
  let { arousal, pressure, doubt } = state, at = fromMs;
  const rest = (untilMs: number) => {
    const elapsed = untilMs - at;
    arousal *= Math.exp(-elapsed / tauMs.arousal); pressure *= Math.exp(-elapsed / tauMs.pressure); doubt *= Math.exp(-elapsed / tauMs.doubt);
    at = untilMs;
  };
  const toward = (value: number, gain: number) => value + gain * (1 - value);
  for (const event of events) {
    if (event === null || typeof event !== 'object' || !time(event.tMs) || event.tMs < at || event.tMs > toMs) return null;
    rest(event.tMs);
    if (event.kind === 'addressed') arousal = toward(arousal, step.addressed);
    else if (event.kind === 'startle') arousal = toward(arousal, step.startle);
    else if (event.kind === 'interrupted') { arousal = toward(arousal, step.interruptedArousal); pressure = toward(pressure, step.interruptedPressure); }
    else if (event.kind === 'failed') doubt = toward(doubt, step.failed);
    else if (event.kind === 'not_found') doubt = toward(doubt, step.notFound);
    else if (event.kind === 'partner_arousal' && unit(event.value)) arousal = toward(arousal, step.partnerArousal * event.value);
    else return null;
  }
  rest(toMs);
  return unit(arousal) && unit(pressure) && unit(doubt) ? Object.freeze({ arousal, pressure, doubt }) : null;
}

/** The five numbers for the decision policy. Only three move: rest falls with arousal, verbosity falls with
 * pressure, risk aversion rises with doubt. */
export function liveAffectModulation(state: LiveAffectState): DecisionModulation {
  const r = LIVE_AFFECT_LIMITS.excursion;
  return Object.freeze({ explorationTemperature: 0.5, proactiveThreshold: 0.5, restBias: 0.5 - r * state.arousal,
    verbosity: 0.5 - r * state.pressure, riskAversion: 0.5 + r * state.doubt });
}

/** Before the choice. Comes back from a fallback when the cooldown is over and a re-arm is left, takes the
 * events since the last read in time order, and gives the modulation to use for this choice. */
export function readLiveAffect(session: LiveAffectSession, toMs: number, events: readonly LiveAffectEvent[]): Readonly<{
  session: LiveAffectSession; modulation: DecisionModulation }> {
  const neutral = (next: LiveAffectSession) => Object.freeze({ session: next, modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
  if (!time(toMs) || toMs < session.atMs) return neutral(failLiveAffect(session, session.atMs));
  let current = session;
  if (current.mode === 'fallback') {
    if (current.rearmsLeft < 1 || toMs - current.fallback!.sinceMs < LIVE_AFFECT_LIMITS.cooldownMs)
      return neutral(Object.freeze({ ...current, atMs: toMs }));
    // The state restarts from neutral at this read; what happened during the cooldown is not replayed.
    current = Object.freeze({ ...current, atMs: toMs, mode: 'live', fallback: null, rearmed: true, rearmsLeft: current.rearmsLeft - 1 });
    events = [];
  }
  const state = advance(current.state, current.atMs, toMs, events);
  if (state === null) return neutral(toFallback(current, 'numeric', toMs));
  return Object.freeze({ session: Object.freeze({ ...current, state, atMs: toMs }), modulation: liveAffectModulation(state) });
}

/** After the choice. `neutralChoice` is what the same decision, mask and seed select under neutral modulation.
 * A round without a selection passes null for both and leaves the streak as it was. */
export function settleLiveAffect(session: LiveAffectSession, round: Readonly<{ neutralChoice: DecisionOption | null;
  choice: DecisionOption | null }>): LiveAffectSession {
  if (session.mode === 'fallback') return session;
  const known = (value: unknown) => value === null || OPTIONS.includes(value as DecisionOption);
  if (round === null || typeof round !== 'object' || !known(round.neutralChoice) || !known(round.choice)
    || (round.neutralChoice === null) !== (round.choice === null)) return toFallback(session, 'numeric', session.atMs);
  if (round.choice === null || round.neutralChoice === null) return session;
  const quietStreak = !QUIET.includes(round.neutralChoice) && QUIET.includes(round.choice) ? session.quietStreak + 1 : 0;
  return quietStreak >= LIVE_AFFECT_LIMITS.quietStreak ? toFallback(session, 'quiet-streak', session.atMs)
    : Object.freeze({ ...session, quietStreak });
}
