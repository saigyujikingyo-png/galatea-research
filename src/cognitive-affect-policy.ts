import type { AffectFeatureShadow } from './affect-feature-shadow.ts';
import { createAffectOutputSmoother } from './affect-output-smoother.ts';
import type { CognitivePolicyRead } from './cognitive-cycle-runtime.ts';

export type CognitiveAffectPolicy = Readonly<{
  read(): CognitivePolicyRead;
  close(): void;
}>;

/** Explicit private AFFECT consumer for CognitiveCycleConfig.decision.read.
 * The original smoother owns all numeric history and reads the original native host once per read.
 * Missing input masks, source/Body UNKNOWN, generations and original TTLs retain their native meaning.
 * Unavailable output refuses preparation; it never becomes a neutral or legacy policy.
 *
 * Motive utilities are a FIXED_ENGINEERING_BASELINE, not learned preference or emotion semantics.
 * The original decision parameters, 0.25 utility weight, bounded biases and hard masks still apply.
 * Initiative is a trusted caller observation, not inferred from affiliation or source text.
 *
 * This consumer checks validity at read time and returns that same read's pure as-of source binding.
 * It performs no second capture, read or step. Subsequent native capture and validation belong to the
 * original cognitive runtime and feature host. This descriptor grants no permission or model-quality
 * claim, and adds no source producer, clock, caller current function or additional guard state.
 * close owns only this consumer's smoother; the borrowed feature host remains its owner's resource.
 */
export function createCognitiveAffectPolicy(
  host: AffectFeatureShadow, readInitiative: () => boolean,
): CognitiveAffectPolicy {
  if (typeof readInitiative !== 'function') throw new Error('COGNITIVE_AFFECT_INITIATIVE_INVALID');
  const smoother = createAffectOutputSmoother(host);
  return Object.freeze({
    read(): CognitivePolicyRead {
      // A callback may change native source state; sample AFFECT only after this trusted observation.
      const initiative = readInitiative();
      if (typeof initiative !== 'boolean') throw new Error('COGNITIVE_AFFECT_INITIATIVE_INVALID');
      const result = smoother.read();
      if (result.status === 'unavailable') throw new Error('COGNITIVE_AFFECT_UNAVAILABLE:' + result.reason);
      const affiliation = 2 * result.motives.affiliation - 1;
      const withdrawal = 2 * result.motives.withdrawal - 1;
      return Object.freeze({
        modulation: result.modulation,
        initiative,
        opportunityUtilities: Object.freeze({
          THINK: 0, RECALL: 0, SPEAK: affiliation, ASK: affiliation, ACT: 0,
          REST: withdrawal, SILENT: withdrawal,
        }),
        source: Object.freeze({ host, modelDigest: result.modelDigest,
          stateGeneration: result.stateGeneration, asOfMonotonicMs: result.asOfMonotonicMs }),
      });
    },
    close(): void { smoother.close(); },
  });
}