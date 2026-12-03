/** Record-only projection of committed native perception. No clock, I/O, NN or second encoder.
 * PR217's affect-live-network owns the 20-value encoding, masks, normalization and own-speech gain.
 * tMs is Core's local monotonic receipt/dispatch boundary, NEVER an edge sampling timestamp. */
import type { RecordRef } from './edge-percept-contract.ts';

export const AFFECT_NATIVE_RECORD = 'affect-native-event-v1';
type NativeBinding = Readonly<{
  tMs: number;
  timeBasis: 'CORE_RECEIVE_MONOTONIC_MS' | 'CORE_DISPATCH_MONOTONIC_MS';
  ref: RecordRef | null; body_id: string; session: string;
  actionId: string | null; nonce: string | null; requestId: string | null;
}>;
type ObservationTime = Readonly<{
  /** Independent original domains, retained for audit only; never subtracted from tMs. */
  edgeTime: Readonly<{ t: number; clock: string }>;
  observedCoreWallSeconds: number | null;
}>;
export type AffectNativeFact = NativeBinding & (
  Readonly<{ kind: 'heard'; addressed: 'to_her' | 'other' | 'unknown';
    current: boolean; late: boolean | null; segment: number | null; turnEnd?: number }> & ObservationTime
  | Readonly<{ kind: 'said'; complete: boolean; interruptedBy: string | null;
    playedUnits: number; totalUnits: number }> & ObservationTime
  | Readonly<{ kind: 'written'; state: 'sent' | 'unsent' | 'handed_over';
    delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED' | null }> & ObservationTime
  | Readonly<{ kind: 'dispatch'; command: 'SAY' | 'WRITE'; state: 'HANDED_OVER' | 'NOT_SENT' | 'UNKNOWN' }>
);
/** Structural subset of the canonical LiveNetworkEvent. Absent values stay absent:
 * arousal/loud/pitchMove/rate/overlap have no native producer in this slice. */
export type NativeAffectEvent = Readonly<{
  kind: 'addressed' | 'interrupted' | 'failed' | 'own_speech';
  tMs: number; values?: Readonly<{ turnEnd: number }>;
}>;
export type NativeAffectRecord = Readonly<{
  schema: typeof AFFECT_NATIVE_RECORD; fact: AffectNativeFact;
  event: NativeAffectEvent | null; selfGenerated: boolean;
}>;

/** Only native settled facts can become events. Dispatch is exposure, not a second outcome.
 * Late/uncertain speech stays in the record but is not a current addressed stimulus. */
export function projectNativeAffectEvent(fact: AffectNativeFact): NativeAffectEvent | null {
  if (!Number.isFinite(fact.tMs) || fact.tMs < 0) throw new Error('AFFECT_NATIVE_TIME');
  if (fact.kind === 'heard') {
    if (fact.addressed !== 'to_her' || !fact.current || fact.late === true || fact.observedCoreWallSeconds === null) return null;
    if (fact.turnEnd !== undefined && (!Number.isFinite(fact.turnEnd) || fact.turnEnd < 0 || fact.turnEnd > 1))
      throw new Error('AFFECT_NATIVE_TURN');
    return Object.freeze({ kind: 'addressed', tMs: fact.tMs,
      ...(fact.turnEnd === undefined ? {} : { values: Object.freeze({ turnEnd: fact.turnEnd }) }) });
  }
  if (fact.kind === 'said') {
    if (fact.ref === null) return Object.freeze({ kind: 'failed', tMs: fact.tMs }); // original proven NOT_SENT
    if (fact.complete) return Object.freeze({ kind: 'own_speech', tMs: fact.tMs });
    if (fact.interruptedBy === 'speech_to_her') return Object.freeze({ kind: 'interrupted', tMs: fact.tMs });
    return null; // stopped/voice_off/fault are facts, not invented partner interruption or NOT_SENT
  }
  if (fact.kind === 'written' && fact.state === 'unsent')
    return Object.freeze({ kind: 'failed', tMs: fact.tMs });
  return null;
}
export function recordNativeAffectFact(fact: AffectNativeFact): NativeAffectRecord {
  const event = projectNativeAffectEvent(fact);
  return Object.freeze({ schema: AFFECT_NATIVE_RECORD, fact, event, selfGenerated: event?.kind === 'own_speech' });
}
