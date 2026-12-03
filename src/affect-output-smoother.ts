import type { AffectFeatureShadow } from './affect-feature-shadow.ts';
import { projectAffectModulation } from './affect-modulation-shadow.ts';
import { advanceAffectOutput, AFFECT_OUTPUT_CENTER, AFFECT_OUTPUT_SLEW_POLICY } from './affect-output-dynamics.ts';
import type { AffectSmoothedModulation, AffectSmoothedMotives } from './affect-output-dynamics.ts';

export type { AffectSmoothedModulation, AffectSmoothedMotives } from './affect-output-dynamics.ts';
export { AFFECT_OUTPUT_SLEW_POLICY } from './affect-output-dynamics.ts';
const common = Object.freeze({ visibility: 'PRIVATE_SHADOW_ONLY' as const,
  policy: AFFECT_OUTPUT_SLEW_POLICY.version, semantics: AFFECT_OUTPUT_SLEW_POLICY.semantics });
export type AffectOutputSmootherResult = Readonly<typeof common> & (
  Readonly<{ status: 'available'; phase: 'neutral' | 'slewed'; modelDigest: string; stateGeneration: number;
    asOfMonotonicMs: number; modulation: AffectSmoothedModulation; motives: AffectSmoothedMotives }>
  | Readonly<{ status: 'unavailable'; reason: string; modulation: null; motives: null }>
);
export type AffectOutputSmoother = Readonly<{
  read(): AffectOutputSmootherResult;
  reset(): void;
  close(): void;
}>;
const center = AFFECT_OUTPUT_CENTER;
const unavailable = (reason: string): AffectOutputSmootherResult => Object.freeze({ ...common,
  status: 'unavailable', reason, modulation: null, motives: null });

/** Explicit, process-local private output only. Construction does not sample the host.
 * Each read uses the original native projector, without fallback, a caller clock, or numeric snapshots.
 * For an unchanged valid generation/model, advance toward the PREVIOUS observed target for the
 * elapsed interval, then retain this read's target. A new target cannot act retroactively.
 * Each coordinate is limited by both elapsed time and the per-read cap. When the cap binds,
 * even a fixed target has different long-interval and split-read trajectories. Changing targets
 * also depend on the sampling schedule. This does not change the raw 16 predictions or clamp endpoints.
 * First reads and reset/invalidation/generation transitions return the explicit engineering center.
 * Those discontinuities are excluded from the rate bound. Center is not BackgroundState neutrality,
 * an emotion claim, or permission to express or act. Neither raw nor invented attribution is returned.
 */
export function createAffectOutputSmoother(host: AffectFeatureShadow): AffectOutputSmoother {
  let busy = false, closedReason: string | null = null;
  let monoHighWater: number | null = null, generationHighWater: number | null = null;
  let lastReadAt: number | null = null, activeGeneration: number | null = null, activeDigest: string | null = null;
  let smoothed: readonly number[] = center, previousTarget: readonly number[] | null = null;
  const clearHistory = (): void => {
    smoothed = center; previousTarget = null; lastReadAt = null; activeGeneration = null; activeDigest = null;
    // A local reset or unavailable source must never authorize a clock/generation rollback.
  };
  const stop = (reason: string): AffectOutputSmootherResult => {
    closedReason ??= reason; clearHistory(); return unavailable(closedReason);
  };
  return Object.freeze({
    read(): AffectOutputSmootherResult {
      if (busy) return stop('reentry');
      if (closedReason !== null) return unavailable(closedReason);
      busy = true;
      try {
        const projection = projectAffectModulation(host);
        // Native clock observers may have reentered read/reset/close while the source was sampled.
        // No result from that outer read can restore this local terminal state.
        if (closedReason !== null) return unavailable(closedReason);
        if (projection.status === 'unavailable') {
          clearHistory();
          if (['invalid-host', 'closed', 'reentry', 'clock-fault', 'network-fault'].includes(projection.reason))
            return stop(projection.reason);
          return unavailable(projection.reason);
        }
        if (projection.selected !== 'affect') return stop('unexpected-projection');
        const at = projection.asOfMonotonicMs, generation = projection.stateGeneration, digest = projection.modelDigest;
        if (!Number.isFinite(at) || at < 0 || at > Number.MAX_SAFE_INTEGER
          || (monoHighWater !== null && at < monoHighWater)) return stop('clock-fault');
        if (!Number.isSafeInteger(generation) || generation < 0
          || (generationHighWater !== null && generation < generationHighWater)) return stop('generation-fault');
        if (typeof digest !== 'string' || !/^[a-f0-9]{64}$/u.test(digest)) return stop('model-fault');
        const m = projection.modulation, motives = projection.motives;
        const target = [m.explorationTemperature, m.proactiveThreshold, m.restBias, m.verbosity, m.riskAversion,
          motives.affiliation, motives.withdrawal];
        if (target.some(value => !Number.isFinite(value) || value < 0 || value > 1)) return stop('numeric-fault');
        monoHighWater = at; generationHighWater = generation;
        const fresh = previousTarget === null || activeGeneration !== generation || activeDigest !== digest;
        if (fresh) smoothed = center;
        else {
          smoothed = advanceAffectOutput(smoothed, previousTarget!, at - lastReadAt!);
        }
        // Only now does the newly observed target become eligible for a future elapsed interval.
        previousTarget = Object.freeze(target); lastReadAt = at; activeGeneration = generation; activeDigest = digest;
        const modulation: AffectSmoothedModulation = Object.freeze({ explorationTemperature: smoothed[0]!,
          proactiveThreshold: smoothed[1]!, restBias: smoothed[2]!, verbosity: smoothed[3]!, riskAversion: smoothed[4]! });
        const outputMotives: AffectSmoothedMotives = Object.freeze({ affiliation: smoothed[5]!, withdrawal: smoothed[6]! });
        return Object.freeze({ ...common, status: 'available', phase: fresh ? 'neutral' : 'slewed',
          modelDigest: digest, stateGeneration: generation, asOfMonotonicMs: at, modulation, motives: outputMotives });
      } catch { return stop('source-fault'); }
      finally { busy = false; }
    },
    reset(): void {
      if (closedReason !== null) return;
      if (busy) { stop('reentry'); return; }
      clearHistory();
    },
    close(): void { stop('closed'); },
  });
}
