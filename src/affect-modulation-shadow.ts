import { isProxy } from 'node:util/types';
import { evaluateCognitiveModulation } from './cognitive-modulation.ts';
import type { CognitiveModulationInput, CognitiveModulationResult } from './cognitive-modulation.ts';
import type { Modulation } from './cognitive-loop-contracts.ts';
import { readAffectFeatureShadow } from './affect-feature-shadow.ts';
import { affectArray, affectInvalid } from './affect-feature-contract.ts';
import { AFFECT_SHADOW_MAPPING, mapAffectOutputTarget } from './affect-output-dynamics.ts';

export { AFFECT_SHADOW_MAPPING } from './affect-output-dynamics.ts';
type Common = Readonly<{ visibility: 'PRIVATE_SHADOW_ONLY'; mapping: typeof AFFECT_SHADOW_MAPPING.version;
  semantics: 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS'; attribution: 'NOT_ESTIMATED' }>;
export type AffectModulationShadowResult = Common & (
  Readonly<{ status: 'available'; selected: 'affect'; modulation: Readonly<Modulation>;
    motives: Readonly<{ affiliation: number; withdrawal: number }>; modelDigest: string; asOfMonotonicMs: number; stateGeneration: number }>
  | Readonly<{ status: 'available'; selected: 'legacy'; modulation: Readonly<Modulation>;
    motives: null; validation: 'DECLARED_AS_OF_ONLY' }>
  | Readonly<{ status: 'unavailable'; selected: 'none'; reason: string; legacy: CognitiveModulationResult | null }>
);
const common: Common = Object.freeze({ visibility: 'PRIVATE_SHADOW_ONLY', mapping: AFFECT_SHADOW_MAPPING.version,
  semantics: 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS', attribution: 'NOT_ESTIMATED' });

/** A bounded data copy before the native reader can call a clock. No caller getter or function is run. */
function copyFallback(value: unknown): unknown {
  let remaining = 2048;
  const copy = (input: unknown, depth: number): unknown => {
    if (--remaining < 0 || depth > 16) affectInvalid();
    if (input === null || input === undefined || typeof input === 'number' || typeof input === 'boolean' || typeof input === 'string') return input;
    if (typeof input !== 'object' || isProxy(input)) affectInvalid();
    if (Array.isArray(input)) return Object.freeze(affectArray(input, 256).map(item => copy(item, depth + 1)));
    if (![Object.prototype, null].includes(Object.getPrototypeOf(input))) affectInvalid();
    const out: Record<string, unknown> = Object.create(null), d = Object.getOwnPropertyDescriptors(input);
    for (const key of Reflect.ownKeys(d)) {
      if (typeof key !== 'string' || !Object.hasOwn(d[key]!, 'value') || !d[key]!.enumerable) affectInvalid();
      out[key] = copy(d[key]!.value, depth + 1);
    }
    return Object.freeze(out);
  };
  return copy(value, 0);
}

/** One explicit private output path. It never adds the legacy and recurrent outputs together.
 * Legacy fallback retains the original evaluator's declared-as-of semantics, not native authority. */
export function projectAffectModulation(host: unknown, fallbackInput?: CognitiveModulationInput): AffectModulationShadowResult {
  let captured: CognitiveModulationInput | undefined;
  if (fallbackInput !== undefined) {
    try { captured = copyFallback(fallbackInput) as CognitiveModulationInput; }
    catch { return Object.freeze({ ...common, status: 'unavailable', selected: 'none', reason: 'invalid-fallback', legacy: null }); }
  }
  const state = readAffectFeatureShadow(host);
  if (state === null) return Object.freeze({ ...common, status: 'unavailable', selected: 'none', reason: 'invalid-host', legacy: null });
  if (state.status === 'available' && state.evidence === 'source-bound' && state.predictions !== null) {
    const target = mapAffectOutputTarget(state.predictions, state.mask), numeric = target.modulation;
    // A single aggregate engineering-background output. This is not nonlinear source attribution.
    const provenance = Object.freeze((Object.keys(numeric) as Array<keyof typeof numeric>).map(parameter =>
      Object.freeze({ parameter, source: 'background' as const, contribution: numeric[parameter] })));
    return Object.freeze({ ...common, status: 'available', selected: 'affect', modelDigest: state.modelDigest,
      asOfMonotonicMs: state.asOfMonotonicMs, stateGeneration: state.stateGeneration, modulation: Object.freeze({ ...numeric, provenance }),
      motives: target.motives });
  }
  if (captured !== undefined) {
    const legacy = evaluateCognitiveModulation(captured);
    if (legacy.status === 'available') return Object.freeze({ ...common, status: 'available', selected: 'legacy',
      modulation: legacy.modulation, motives: null, validation: 'DECLARED_AS_OF_ONLY' });
    return Object.freeze({ ...common, status: 'unavailable', selected: 'none', reason: legacy.reason, legacy });
  }
  return Object.freeze({ ...common, status: 'unavailable', selected: 'none', reason: state.reason ?? 'no-prediction', legacy: null });
}
