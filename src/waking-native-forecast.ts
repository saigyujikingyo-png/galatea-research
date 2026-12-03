import { readLiveNetwork, startLiveNetwork } from './affect-live-network.ts';
import type { LiveNetworkEvent, LiveNetworkSession, LiveNetworkWeights } from './affect-live-network.ts';
import { createExpressionHabituation, fitExpressionDirections, readAffectExpression } from './affect-expression-directions.ts';
import type { SpeechProsody } from './edge-percept-contract.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from './affect-live-state.ts';
import type { DecisionModulation } from './cognitive-decision-policy.ts';

export type WakingLink = Readonly<{ sinceMs: number; generation: number; current(): boolean }>;
export type NativeForecastConfig = Readonly<{ weights: LiveNetworkWeights; expressionDirections?: true; wake(): WakingLink | null }>;
export type NativeForecastTrace = Readonly<{ status: 'applied' | 'at-rest' | 'unavailable';
  weightsSha256: string; asOfMs: number | null; eventCount: number;
  predictions: readonly number[]; modulation: DecisionModulation }>;
export type NativeForecastCut = Readonly<{ trace: NativeForecastTrace; current(): boolean; expression?(atMs: number): SpeechProsody | undefined }>;

/** The supervised native-event GRU shares the commit clock with the value backbone.
 * Only the original event rows advance it. A captured cut remains attached to the
 * model request that saw it, even when a later request captures a different cut. */
export function createWakingNativeForecast(config: NativeForecastConfig) {
  const { weights, wake } = config;
  const basis = config.expressionDirections ? fitExpressionDirections(weights) : null;
  startLiveNetwork(weights, 0); // Validate the loader identity without consuming an event.
  let link: WakingLink | null = null, session: LiveNetworkSession | null = null;
  let count = 0, failed = false;
  let familiarity = basis ? createExpressionHabituation() : null, expressionGain = 1, heardExternal = false;
  function unavailable(): NativeForecastTrace {
    return Object.freeze({ status: 'unavailable', weightsSha256: weights.sha256, asOfMs: null,
      eventCount: 0, predictions: Object.freeze([]), modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
  }
  function align(asOfMs: number) {
    try {
      if (link?.current()) return asOfMs >= link.sinceMs ? link : null;
      link = wake();
    } catch { link = null; }
    session = null; count = 0; failed = false;
    familiarity = basis ? createExpressionHabituation() : null; expressionGain = 1; heardExternal = false;
    if (link === null || !Number.isFinite(link.sinceMs) || link.sinceMs < 0) { link = null; return null; }
    if (asOfMs < link.sinceMs) return null;
    try { return link.current() ? link : null; } catch { return null; }
  }
  return {
    captureDispatch(): (() => boolean) | null {
      try { const stamp = wake(); return stamp?.current() ? stamp.current : null; } catch { return null; }
    },
    consume(input: Readonly<{ asOfMs: number; events: readonly LiveNetworkEvent[]; overflow: boolean }>) {
      const current = align(input.asOfMs);
      if (current === null || failed) return;
      if (input.overflow) { failed = true; return; }
      const events = input.events.filter(event => event.tMs >= current.sinceMs);
      if (events.length === 0) return;
      try {
        session ??= startLiveNetwork(weights, current.sinceMs);
        session = readLiveNetwork(weights, session, input.asOfMs, events).session;
        failed = session.mode !== 'live';
        if (!failed) {
          count += events.length;
          if (familiarity) {
            heardExternal ||= events.some(event => event.kind !== 'own_speech');
            expressionGain = familiarity.observe(events);
          }
        }
      } catch { failed = true; }
    },
    capture(asOfMs: number): NativeForecastCut | null {
      const current = align(asOfMs);
      if (current === null || failed) return null;
      try {
        session ??= startLiveNetwork(weights, current.sinceMs);
        session = readLiveNetwork(weights, session, asOfMs, []).session;
        if (session.mode !== 'live') { failed = true; return null; }
        const trace: NativeForecastTrace = Object.freeze({ status: session.excess.some(x => x > 0) ? 'applied' : 'at-rest',
          weightsSha256: weights.sha256, asOfMs, eventCount: count, predictions: session.predictions, modulation: session.modulation });
        const source = session, gain = expressionGain;
        const valid = () => !failed && link === current && current.current();
        const expression = basis && heardExternal ? (atMs: number) => {
          try {
            if (!valid() || atMs < source.atMs) return undefined;
            const atSpeech = atMs === source.atMs ? source : readLiveNetwork(weights, source, atMs, []).session;
            return readAffectExpression(basis, atSpeech, atMs, gain);
          } catch { return undefined; }
        } : undefined;
        return Object.freeze({ trace, current: valid, ...(expression ? { expression } : {}) });
      } catch { failed = true; return null; }
    },
    resolve(cut: NativeForecastCut | null | undefined): NativeForecastTrace {
      try { if (cut?.current()) return cut.trace; } catch { /* Lost waking link. */ }
      return unavailable();
    },
  };
}
