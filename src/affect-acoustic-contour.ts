import { advanceStimulusRecovery, createStimulusRecovery } from './affect-stimulus-recovery.ts';
import type { AffectStimulusRecoveryState } from './affect-stimulus-recovery.ts';
import type { AcousticObservationRead } from './affect-acoustic-input.ts';

/** The paired PCM study uses B12 F0 slope (semitones/s) and effective level (dBFS).
 * These are sensory coordinates and do not classify a person's emotions. */
export function measuredContourDrive(slope: number, dbfs: number) {
  const contour = Math.max(-1, Math.min(1, slope / 6));
  const strength = Math.max(0, Math.min(1, (dbfs + 50) / 25));
  return { contour, drive: contour * strength };
}

export type AcousticContourRead = Readonly<{
  sourceEpoch: string; sampleSeq: number; contour: number; drive: number;
  gain: number; adaptedDrive: number; levelAtArrival: number; validUntilMs: number;
}>;

/** Owned by one awake subject instance. D6 has independent measurement windows. Its
 * original startle/reflex channel never passes through this soft prosody multiplier. */
export function createAcousticContourReadout() {
  let state: AffectStimulusRecoveryState | undefined;
  let generation = -1;
  let session = '';
  let asleep = false;
  let wakeMs = -Infinity;
  return {
    setSleeping(sleeping: boolean, nowMs: number) {
      if (asleep === sleeping) return;
      asleep = sleeping;
      state = undefined;
      if (!sleeping) wakeMs = nowMs;
    },
    read(input: AcousticObservationRead, bodyWakeMs = -Infinity): AcousticContourRead | null {
      if (bodyWakeMs > wakeMs) {
        wakeMs = bodyWakeMs;
        state = undefined;
      }
      if (input.mode !== 'live' || !Number.isFinite(input.validUntilMs) || input.validUntilMs <= input.arrivalMs) return null;
      // The native link maps each endpoint separately. End-time uncertainty cannot be reused at the start.
      if (asleep || (wakeMs !== -Infinity && (input.sourceStartLowerMs === null || input.sourceStartLowerMs < wakeMs))) return null;
      const b12 = input.samples.find(s => s.group === 'B12' && s.status === 'new');
      if (!b12 || !b12.mask[2] || !b12.mask[4]) return null;
      if (!state || generation !== input.generation || session !== input.session) {
        state = createStimulusRecovery(0, input.arrivalMs, b12.sourceEpoch);
        generation = input.generation;
        session = input.session;
      }
      const { contour, drive } = input.valueControl === 'zero-scaled-v1'
        ? { contour: 0, drive: 0 } : measuredContourDrive(b12.values[2]!, b12.values[4]!);
      const next = advanceStimulusRecovery(state, input.arrivalMs, {
        sourceEpoch: b12.sourceEpoch, sampleSeq: b12.sampleSeq, validUntilMs: input.validUntilMs,
        contour, drive, reflex: false,
      });
      state = next.state;
      if (next.status !== 'NEW') return null;
      return Object.freeze({ sourceEpoch: b12.sourceEpoch, sampleSeq: b12.sampleSeq, contour, drive,
        gain: next.gain, adaptedDrive: drive * next.gain, levelAtArrival: next.level, validUntilMs: state.held!.validUntilMs });
    },
  };
}
