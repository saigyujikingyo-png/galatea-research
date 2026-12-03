/** Explicit local assembly, never an artifact-quality or deployment approval.
 * Keep the existing subject configuration, custody and all sensory/sleep owners.
 * The physiology study's seven forecast heads were not supervised: its trained
 * outlet is actionValueV2, with forecast modulation disabled. A null current goal
 * leaves task value unknown; it does not invent a task or disable physiology.
 */
import { createHash } from 'node:crypto';
import { isAbsolute } from 'node:path';
import { readBounded } from '../src/anchored-codec.ts';
import { fields } from '../src/wf1-json.ts';
import { loadLiveNetwork } from '../src/affect-live-network.ts';
import type { LiveNetworkWeights } from '../src/affect-live-network.ts';
import { loadLiveNetworkN2, liveNetworkN2Groups } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../src/affect-live-network-n2.ts';
import { bindAcousticNetwork } from '../src/affect-acoustic-input.ts';
import type { AcousticObservationOptions } from '../src/affect-acoustic-input.ts';
import { loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Weights } from '../src/cognitive-action-value-v2.ts';
import type { ActionValueGoal } from '../src/cognitive-action-value.ts';
import { FIXED_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';

export const WAKING_AFFECT_POLICY = Object.freeze({ ...FIXED_DECISION_POLICY,
  temperatureBase: 0.7, temperatureSlope: 0, selection: 'top' as const });
export type AffectArtifactFiles = Readonly<{ manifestPath: string; manifestSha256: string;
  weightsPath: string; weightsSha256: string }>;
export type WakingAcousticInput = Readonly<{ target: 'backbone'; maxAgeMs: number }>
  | Readonly<{ target: 'observation'; network: AffectArtifactFiles; maxAgeMs: number; valueControl?: 'zero-scaled-v1' }>;
type AcousticReadoutFile = Readonly<{ path: string; sha256: string; maxUtility: number }>;
export type WakingAffectSpec = (Readonly<{ kind: 'forecast'; network: AffectArtifactFiles }>
  | Readonly<{ kind: 'physiology-value'; network: AffectArtifactFiles; value: AffectArtifactFiles }>) & Readonly<{
    acousticInput?: WakingAcousticInput; nativeForecast?: AffectArtifactFiles; expressionDirections?: true; acousticReadout?: AcousticReadoutFile }>;
export type WakingAffectProfile = Readonly<{ spec: WakingAffectSpec; backbone: LiveNetworkN2Weights;
  nativeForecast?: LiveNetworkWeights; acousticReadout?: Readonly<{ bytes: Uint8Array; sha256: string; maxUtility: number }>;
  value: ActionValueV2Weights | null; acousticObservation?: AcousticObservationOptions; coverage: Readonly<{ groups: readonly string[];
    sourceVersions: LiveNetworkN2Weights['sourceVersions']; e64Connected: boolean;
    forecastModulation: boolean; requiresDenseRecord: boolean; acousticTarget?: 'observation' | 'backbone' }> }>;
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function fail(code: string): never { throw new Error('WAKING_AFFECT_' + code); }
function artifactFiles(input: unknown): AffectArtifactFiles {
  const r = fields(input, ['manifestPath', 'manifestSha256', 'weightsPath', 'weightsSha256']);
  for (const k of ['manifestPath', 'weightsPath'] as const)
    if (typeof r[k] !== 'string' || !isAbsolute(r[k])) fail('PATH');
  for (const k of ['manifestSha256', 'weightsSha256'] as const)
    if (typeof r[k] !== 'string' || !/^[0-9a-f]{64}$/.test(r[k])) fail('SHA');
  return Object.freeze({ manifestPath: r.manifestPath as string, manifestSha256: r.manifestSha256 as string,
    weightsPath: r.weightsPath as string, weightsSha256: r.weightsSha256 as string });
}
function readArtifact(files: AffectArtifactFiles) {
  const m = readBounded(files.manifestPath, 4096), w = readBounded(files.weightsPath, 64 * 1024 * 1024);
  if (sha(m) !== files.manifestSha256 || sha(w) !== files.weightsSha256) fail('ARTIFACT_HASH');
  return { manifest: JSON.parse(m.toString('utf8')) as unknown, bytes: w };
}
function acousticInput(input: unknown, backbone: LiveNetworkN2Weights): Readonly<{ spec: WakingAcousticInput; observation?: AcousticObservationOptions }> {
  const r = fields(input, ['target', 'maxAgeMs'], ['network', 'valueControl']);
  if (r.target === 'backbone') {
    if (Object.hasOwn(r, 'network') || Object.hasOwn(r, 'valueControl')) fail('ACOUSTIC_BACKBONE');
    const { maxAgeMs } = bindAcousticNetwork(backbone, r.maxAgeMs);
    return { spec: Object.freeze({ target: r.target, maxAgeMs }) };
  }
  if (r.target !== 'observation' || (Object.hasOwn(r, 'valueControl') && r.valueControl !== 'zero-scaled-v1')) fail('ACOUSTIC_OBSERVATION');
  const network = artifactFiles(r.network), n = readArtifact(network);
  const weights = loadLiveNetworkN2(n.manifest, n.bytes, network.weightsSha256);
  const { maxAgeMs } = bindAcousticNetwork(weights, r.maxAgeMs);
  const control = r.valueControl === 'zero-scaled-v1' ? { valueControl: r.valueControl as 'zero-scaled-v1' } : {};
  return { spec: Object.freeze({ target: r.target, network, maxAgeMs, ...control }), observation: Object.freeze({ weights, maxAgeMs, ...control }) };
}
/** Reuse the production loaders. Hashes prove identity, never training or quality. */
export function loadWakingAffectProfile(input: unknown): WakingAffectProfile {
  const r = fields(input, ['kind', 'network'], ['value', 'acousticInput', 'nativeForecast', 'acousticReadout', 'expressionDirections']);
  if (r.kind !== 'forecast' && r.kind !== 'physiology-value') fail('KIND');
  if ((r.kind === 'physiology-value') !== Object.hasOwn(r, 'value')) fail('VALUE_PAIR');
  const network = artifactFiles(r.network), n = readArtifact(network);
  const backbone = loadLiveNetworkN2(n.manifest, n.bytes, network.weightsSha256);
  let value: ActionValueV2Weights | null = null, spec: WakingAffectSpec;
  if (r.kind === 'physiology-value') {
    const files = artifactFiles(r.value), v = readArtifact(files);
    value = loadActionValueV2(v.manifest, v.bytes, files.weightsSha256);
    const b = value.manifest.backbone;
    if (b.manifestSha256 !== network.manifestSha256 || b.weightsSha256 !== backbone.sha256
      || b.format !== backbone.format || b.physiologyProfile !== backbone.physiologyProfile
      || value.manifest.hidden !== backbone.hidden) fail('BACKBONE_BINDING');
    spec = Object.freeze({ kind: r.kind, network, value: files });
  } else spec = Object.freeze({ kind: r.kind, network });
  if (Object.hasOwn(r, 'acousticInput') && backbone.e64Binding !== null) fail('ACOUSTIC_E64_CONFLICT');
  const acoustic = Object.hasOwn(r, 'acousticInput') ? acousticInput(r.acousticInput, backbone) : undefined;
  if (acoustic?.spec.target === 'backbone' && value !== null) fail('ACOUSTIC_DECISION_VALUE');
  if (acoustic !== undefined) spec = Object.freeze({ ...spec, acousticInput: acoustic.spec });
  let nativeForecast: LiveNetworkWeights | undefined;
  if (Object.hasOwn(r, 'nativeForecast')) {
    if (value === null || backbone.physiologyProfile === undefined) fail('NATIVE_FORECAST_PAIR');
    const files = artifactFiles(r.nativeForecast), artifact = readArtifact(files);
    nativeForecast = loadLiveNetwork(artifact.manifest, artifact.bytes, files.weightsSha256);
    spec = Object.freeze({ ...spec, nativeForecast: files });
  }
  if (Object.hasOwn(r, 'expressionDirections')) {
    if (r.expressionDirections !== true || nativeForecast === undefined) fail('EXPRESSION_REQUIRES_NATIVE_FORECAST');
    spec = Object.freeze({ ...spec, expressionDirections: true as const });
  }
  let acousticReadout: WakingAffectProfile['acousticReadout'];
  if (Object.hasOwn(r, 'acousticReadout')) {
    if (acoustic?.observation === undefined) fail('READOUT_REQUIRES_OBSERVATION');
    const h = fields(r.acousticReadout, ['path', 'sha256', 'maxUtility']);
    if (typeof h.path !== 'string' || !isAbsolute(h.path) || typeof h.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(h.sha256)
      || typeof h.maxUtility !== 'number' || !Number.isFinite(h.maxUtility) || h.maxUtility <= 0 || h.maxUtility > 0.2) fail('READOUT_CONFIG');
    const bytes = readBounded(h.path, 32 * 1024);
    if (sha(bytes) !== h.sha256) fail('ARTIFACT_HASH');
    acousticReadout = Object.freeze({ bytes, sha256: h.sha256, maxUtility: h.maxUtility });
    spec = Object.freeze({ ...spec, acousticReadout: Object.freeze({ path: h.path, sha256: h.sha256, maxUtility: h.maxUtility }) });
  }
  return Object.freeze({ spec, backbone, value, ...(nativeForecast === undefined ? {} : { nativeForecast }),
    ...(acousticReadout === undefined ? {} : { acousticReadout }), ...(acoustic?.observation === undefined ? {} : { acousticObservation: acoustic.observation }), coverage: Object.freeze({
    groups: liveNetworkN2Groups(backbone), sourceVersions: backbone.sourceVersions,
    e64Connected: backbone.e64Binding !== null, forecastModulation: nativeForecast !== undefined || (value === null && acoustic?.spec.target !== 'backbone'),
    ...(acoustic === undefined ? {} : { acousticTarget: acoustic.spec.target }),
    requiresDenseRecord: acoustic?.spec.target !== 'backbone' && ['B12', 'D6', 'E64'].some(k =>
      backbone.sourceVersions[k as 'B12' | 'D6' | 'E64'].startsWith('disabled-')),
  }) });
}
/** Call immediately before the original createCp1LocalBindings(config, ports).
 * Existing sensory, sleep, speech-preparation, budget, memory and identity fields
 * retain their original objects. No lifecycle, model request or new owner is made.
 * With disabled dense neural groups, an absent feature setting is made explicitly
 * record-only. An existing perception setting is a conflict, never downgraded.
 */
export function withWakingAffectProfile(base: Cp1LocalBindingsConfig, profile: WakingAffectProfile,
  goal: () => ActionValueGoal | null): Cp1LocalBindingsConfig {
  if (typeof goal !== 'function') fail('GOAL_SOURCE');
  if (base.decision.affect !== undefined && base.decision.affect.mode !== 'off') fail('ALREADY_ENABLED');
  if (base.cognition?.actionValue !== undefined || base.cognition?.actionValueV2 !== undefined) fail('VALUE_ALREADY_ENABLED');
  let perception = base.perception;
  const acoustic = profile.spec.acousticInput;
  if (acoustic?.target === 'backbone') {
    if (profile.value !== null) fail('ACOUSTIC_DECISION_VALUE');
    if (perception.affectFeatures !== undefined) fail('DENSE_INPUT_COMPATIBILITY');
    perception = { ...perception, affectFeatures: { mode: 'acoustic', ...bindAcousticNetwork(profile.backbone, acoustic.maxAgeMs) } };
  } else if (profile.coverage.requiresDenseRecord) {
    if (perception.affectFeatures !== undefined && perception.affectFeatures.mode !== 'record') fail('DENSE_INPUT_COMPATIBILITY');
    if (perception.affectFeatures === undefined) perception = { ...perception, affectFeatures: { mode: 'record' } };
  }
  if (profile.acousticObservation !== undefined) {
    if (perception.acousticObservation !== undefined) fail('ACOUSTIC_ALREADY_CONFIGURED');
    perception = { ...perception, acousticObservation: profile.acousticObservation };
  }
  if (profile.backbone.physiologyProfile !== undefined
    && (base.sleep?.physiology.v2?.profile !== 'PHYSIOLOGY_V2' || base.sleep.v2 === undefined)) fail('PHYSIOLOGY_OWNER_REQUIRED');
  if (base.wakingCoupling !== undefined) fail('ALREADY_ENABLED');
  const coupling = profile.nativeForecast === undefined && profile.acousticReadout === undefined ? {} :
    { wakingCoupling: Object.freeze({ ...(profile.nativeForecast === undefined ? {} : { nativeForecast: profile.nativeForecast }),
      ...(profile.spec.expressionDirections ? { expressionDirections: true as const } : {}),
      ...(profile.acousticReadout === undefined ? {} : { acousticReadout: profile.acousticReadout }) }) };
  return { ...base, ...coupling, perception, observationVersion: 'V2', decision: { ...base.decision,
    parameters: WAKING_AFFECT_POLICY, modulation: LIVE_AFFECT_NEUTRAL_MODULATION,
    affect: { mode: 'network-n2', manifestPath: profile.spec.network.manifestPath,
      weightsPath: profile.spec.network.weightsPath, weightsSha256: profile.spec.network.weightsSha256,
      ...(profile.value === null && acoustic?.target !== 'backbone' ? {} : { usePredictedModulation: false as const }) } },
    ...(profile.value === null ? {} : { cognition: { ...base.cognition,
      actionValueV2: { weights: profile.value, goal } } }) };
}
