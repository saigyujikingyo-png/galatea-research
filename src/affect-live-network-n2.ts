import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { LIVE_N2_INPUT_UNITS, scaleN2MaskedValue } from './affect-n2-unit-scaling.ts';
import { VISUAL_NEURAL_PROFILE, VISUAL_NEURAL_SOURCE_VERSION } from './visual-neural-input.ts';
import type { DecisionOption } from './cognitive-decision-codec.ts';
import type { DecisionModulation } from './cognitive-decision-policy.ts';
import { LIVE_AFFECT_LIMITS, LIVE_AFFECT_NEUTRAL_MODULATION, liveAffectModulation } from './affect-live-state.ts';

/** Pure n2 forward/readout. Tensor layout, source/label semantics and comparison boundary:
 * research/affect-live-n2/CONTRACT.md. No clocks, I/O, training or native producer claims. */
export const LIVE_NETWORK_N2_FORMAT = 'affect-live-n2';
export const LIVE_NETWORK_N2_PRIOR_FORMAT = 'affect-live-n2-prior-v1';
export const LIVE_NETWORK_N2_MEASUREMENT_PROFILE = 'source-sample-v1';
export const LIVE_NETWORK_N2_TASK_PROFILE = 'observed-task-v1';
export const LIVE_NETWORK_N2_TASK_SOURCE_VERSION = 'core-task-feedback/1';
export const LIVE_NETWORK_N2_TRANSITION_PROFILE = 'rms-bounded-v1';
export const LIVE_NETWORK_N2_WRITE_PROFILE = 'source-time-split-v1';
export const LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE = 'P16-v1';
export const LIVE_NETWORK_N2_AMBIENT_PROFILE = 'A12-v1';
export const LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION = 'zero-v1';
export const LIVE_NETWORK_N2_PHYSIOLOGY_SOURCE = 'core-physiology/1';
export const LIVE_NETWORK_N2_AMBIENT_SOURCE = 'ambient-attention/1';
export const LIVE_NETWORK_N2_GROUPS = Object.freeze(['native19', 'B12', 'D6', 'E64'] as const);
export const LIVE_NETWORK_N2_DIMENSIONS = Object.freeze({ native19: 19, B12: 12, D6: 6, E64: 64, T15: 15, P16: 16, A12: 12, V12: 12 });
export const LIVE_NETWORK_N2_HEADS = Object.freeze(['p1_10', 'p1_30', 'p1_120', 'p2_10', 'p2_30', 'p2_120', 'p3_next'] as const);
export const LIVE_NETWORK_N2_LIMITS = Object.freeze({ hiddenMax: 1024, projectionMax: 512, events: 256,
  tauMinMs: 5_000, tauMaxMs: 1_800_000, holdMs: 120_000, quietMs: 600_000, gapScaleS: 3600 });
export type LiveNetworkN2BaseGroup = typeof LIVE_NETWORK_N2_GROUPS[number];
export type LiveNetworkN2Group = LiveNetworkN2BaseGroup | 'T15' | 'P16' | 'A12' | 'V12';
export type LiveNetworkN2Sources = Readonly<Record<LiveNetworkN2BaseGroup, string> & Partial<Record<'T15' | 'P16' | 'A12' | 'V12', string>>>;
export type LiveNetworkN2E64Binding = Readonly<{ modelSha256: string; preprocessVersion: string; language: 'zh' | 'ja' | 'en' }>;
export type LiveNetworkN2Shape = Readonly<{ hidden: number; projection: number; layers: 1 | 2; gainMode: 'fixed' | 'learned';
  taskFeedbackProfile?: typeof LIVE_NETWORK_N2_TASK_PROFILE;
  physiologyProfile?: typeof LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE;
  ambientProfile?: typeof LIVE_NETWORK_N2_AMBIENT_PROFILE; visualProfile?: typeof VISUAL_NEURAL_PROFILE }>;
export type LiveNetworkN2ReadoutBaseline = Readonly<{ estimator: 'scene-macro-known-v1'; probabilities: readonly number[];
  trainManifestSha256: string; labelRuleSha256: string }>;
export type LiveNetworkN2Manifest = LiveNetworkN2Shape & Readonly<{
  sourceVersions: LiveNetworkN2Sources; e64Binding: LiveNetworkN2E64Binding | null; weightsSha256: string;
  measurementProfile?: typeof LIVE_NETWORK_N2_MEASUREMENT_PROFILE; inputUnits?: typeof LIVE_N2_INPUT_UNITS; transitionProfile?: typeof LIVE_NETWORK_N2_TRANSITION_PROFILE; writeProfile?: typeof LIVE_NETWORK_N2_WRITE_PROFILE;
  physiologyValueAblation?: typeof LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION;
  physiologyMaxAgeMs?: number }>
  & (Readonly<{ format: typeof LIVE_NETWORK_N2_FORMAT }>
    | Readonly<{ format: typeof LIVE_NETWORK_N2_PRIOR_FORMAT; readoutBaseline: LiveNetworkN2ReadoutBaseline }>);
export type LiveNetworkN2Observation = Readonly<{ sourceVersion: string; values: readonly number[];
  mask: readonly boolean[]; ageMs: number | null;
  measurement?: Readonly<{ sourceEpoch: string; sampleSeq: number }> }>;
export type LiveNetworkN2Event = Readonly<{ arrivalMs: number; externalStimulus: boolean;
  groups: Readonly<Partial<Record<LiveNetworkN2Group, LiveNetworkN2Observation>>> }>;
export type LiveNetworkN2Weights = LiveNetworkN2Shape & Readonly<{ format: typeof LIVE_NETWORK_N2_FORMAT | typeof LIVE_NETWORK_N2_PRIOR_FORMAT; sha256: string;
  readoutBaseline?: LiveNetworkN2ReadoutBaseline;
  measurementProfile?: typeof LIVE_NETWORK_N2_MEASUREMENT_PROFILE; inputUnits?: typeof LIVE_N2_INPUT_UNITS; transitionProfile?: typeof LIVE_NETWORK_N2_TRANSITION_PROFILE; writeProfile?: typeof LIVE_NETWORK_N2_WRITE_PROFILE;
  physiologyValueAblation?: typeof LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION;
  physiologyMaxAgeMs?: number;
  sourceVersions: LiveNetworkN2Manifest['sourceVersions']; e64Binding: LiveNetworkN2E64Binding | null; rest: readonly number[] }>;
export type LiveNetworkN2Session = Readonly<{ hidden: readonly (readonly number[])[]; atMs: number; lastEventMs: number;
  lastExternalMs: number; predictions: readonly number[]; excessRaw: readonly number[]; excess: readonly number[];
  modulation: DecisionModulation; mode: 'live' | 'fallback';
  /** Diagnostic only: consecutive non-quiet neutral choices changed to REST/SILENT. */
  quietStreak: number;
  /** Diagnostic only: consecutive REST/SILENT neutral choices changed to a non-quiet choice; not playback evidence. */
  activeStreak: number;
  fallback: Readonly<{ reason: 'numeric'; sinceMs: number }> | null;
  measurementReports?: readonly LiveNetworkN2MeasurementReport[] }>;
export type LiveNetworkN2MeasurementReport = Readonly<{ group: 'B12' | 'D6' | 'P16' | 'A12' | 'V12'; sourceEpoch: string; sampleSeq: number;
  arrivalMs: number; ageMs: number | null; status: 'new' | 'duplicate' | 'out_of_window' }>;
export type LiveNetworkN2HiddenRead = Readonly<{ atMs: number; weightsSha256: string; topHidden: readonly number[] }>;
export type LiveNetworkN2Tensor = Readonly<{ name: string; shape: readonly number[]; offset: number; length: number }>;

type GroupTensors = Readonly<{ weight: Float64Array; bias: Float64Array; missing: Float64Array;
  gainProjection?: Float64Array; gainHidden?: Float64Array; gainAgeKnown?: Float64Array;
  gainObservedFraction?: Float64Array; gainBias?: Float64Array }>;
type LayerTensors = Readonly<{ weight_ih: Float64Array; weight_hh: Float64Array; bias_ih: Float64Array;
  bias_hh: Float64Array; tauMs: Float64Array }>;
type Tensors = Readonly<{ groups: Readonly<Partial<Record<LiveNetworkN2Group, GroupTensors>>>;
  gapWeight: Float64Array; gapBias: Float64Array; layers: readonly LayerTensors[]; headWeight: Float64Array; headBias: Float64Array }>;
const loaded = new WeakMap<LiveNetworkN2Weights, Tensors>();
/** Authenticate the native loaded handle before reading its declared input contract. */
export function isLoadedLiveNetworkN2(value: unknown): value is LiveNetworkN2Weights {
  return typeof value === 'object' && value !== null && loaded.has(value as LiveNetworkN2Weights);
}
const owners = new WeakMap<LiveNetworkN2Session, LiveNetworkN2Weights>();
type SamplePayload = Readonly<{ values: readonly number[]; mask: readonly boolean[] }>;
type MeasurementWindow = Readonly<{ sourceEpoch: string; high: number; seen: bigint; samples: ReadonlyMap<number, SamplePayload> }>;
type MeasurementWindows = Readonly<Partial<Record<LiveNetworkN2MeasurementReport['group'], MeasurementWindow>>>;
const measurementWindows = new WeakMap<LiveNetworkN2Session, MeasurementWindows>();
type SourceArrivals = Readonly<Partial<Record<LiveNetworkN2Group, number>>>;
const sourceArrivals = new WeakMap<LiveNetworkN2Session, SourceArrivals>();
type SourceWrite = Readonly<{ elapsedMs: number; initial: boolean }>;
function sourceWrite(weights: LiveNetworkN2Weights, event: LiveNetworkN2Event, prior: SourceArrivals): { write: SourceWrite; arrivals: SourceArrivals } {
  const next = { ...prior }; let elapsed = 0, initial = Object.hasOwn(event.groups, 'T15');
  const continuous = liveNetworkN2Groups(weights).filter(g => g !== 'T15');
  for (const group of continuous) {
    if (!Object.hasOwn(event.groups, group)) continue;
    const previous = prior[group];
    if (previous === undefined) initial = true;
    else elapsed += (event.arrivalMs - previous) / continuous.length;
    next[group] = event.arrivalMs;
  }
  return { write: { elapsedMs: elapsed, initial }, arrivals: Object.freeze(next) };
}
const MEASUREMENT_WINDOW = 256;
const MEASUREMENT_BITS = (1n << BigInt(MEASUREMENT_WINDOW)) - 1n;
const QUIET: readonly DecisionOption[] = ['REST', 'SILENT'];
const OPTIONS: readonly DecisionOption[] = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'];
const READOUT = [1, 4, 6] as const;
const sigmoid = (x: number) => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
const time = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x) && x >= 0;
const sha = (x: unknown): x is string => typeof x === 'string' && /^[0-9a-f]{64}$/.test(x);
const phi = (ms: number) => Math.min(1, Math.log1p(ms / 1000) / Math.log1p(LIVE_NETWORK_N2_LIMITS.gapScaleS));
function refuse(): never { throw new Error('LIVE_NETWORK_N2_INPUT'); }
function record(value: unknown, keys?: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value) || Array.isArray(value)) refuse();
  const proto = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) refuse();
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(value);
  if (names.some(k => typeof k !== 'string' || !Object.hasOwn(descriptors[k]!, 'value'))
    || (keys !== undefined && (names.length !== keys.length || names.some(k => !keys.includes(k as string))))) refuse();
  return value as Record<string, unknown>;
}
function string(value: unknown, max = 256): string {
  if (typeof value !== 'string' || value.length === 0 || Buffer.byteLength(value, 'utf8') > max) refuse();
  return value;
}
function shape(value: unknown): LiveNetworkN2Shape {
  const r = record(value);
  record(r, ['hidden', 'projection', 'layers', 'gainMode', ...['taskFeedbackProfile', 'physiologyProfile', 'ambientProfile', 'visualProfile'].filter(k => Object.hasOwn(r, k))]);
  if (Object.hasOwn(r, 'taskFeedbackProfile') && r.taskFeedbackProfile !== LIVE_NETWORK_N2_TASK_PROFILE) refuse();
  if (Object.hasOwn(r, 'physiologyProfile') && r.physiologyProfile !== LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE) refuse();
  if (Object.hasOwn(r, 'ambientProfile') && r.ambientProfile !== LIVE_NETWORK_N2_AMBIENT_PROFILE) refuse();
  if (Object.hasOwn(r, 'visualProfile') && r.visualProfile !== VISUAL_NEURAL_PROFILE) refuse();
  if (!Number.isInteger(r.hidden) || Number(r.hidden) < 1 || Number(r.hidden) > LIVE_NETWORK_N2_LIMITS.hiddenMax
    || !Number.isInteger(r.projection) || Number(r.projection) < 1 || Number(r.projection) > LIVE_NETWORK_N2_LIMITS.projectionMax
    || (r.layers !== 1 && r.layers !== 2) || (r.gainMode !== 'fixed' && r.gainMode !== 'learned')) refuse();
  return { hidden: r.hidden as number, projection: r.projection as number, layers: r.layers, gainMode: r.gainMode,
    ...(r.taskFeedbackProfile === LIVE_NETWORK_N2_TASK_PROFILE ? { taskFeedbackProfile: r.taskFeedbackProfile } : {}),
    ...(r.physiologyProfile === LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE ? { physiologyProfile: r.physiologyProfile } : {}),
    ...(r.ambientProfile === LIVE_NETWORK_N2_AMBIENT_PROFILE ? { ambientProfile: r.ambientProfile } : {}),
    ...(r.visualProfile === VISUAL_NEURAL_PROFILE ? { visualProfile: r.visualProfile } : {}) };
}
function readoutBaseline(value: unknown): LiveNetworkN2ReadoutBaseline {
  const r = record(value, ['estimator', 'probabilities', 'trainManifestSha256', 'labelRuleSha256']);
  if (r.estimator !== 'scene-macro-known-v1' || !sha(r.trainManifestSha256) || !sha(r.labelRuleSha256)
    || !Array.isArray(r.probabilities) || isProxy(r.probabilities) || r.probabilities.length !== 7) refuse();
  const descriptors = Object.getOwnPropertyDescriptors(r.probabilities), names = Reflect.ownKeys(r.probabilities);
  if (names.length !== 8 || names.some(k => typeof k !== 'string' || !Object.hasOwn(descriptors[k]!, 'value')
    || (k !== 'length' && !/^[0-6]$/.test(k)))) refuse();
  const probabilities = Array.from({ length: 7 }, (_, i) => {
    const p: unknown = descriptors[String(i)]?.value;
    if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) refuse();
    return p;
  });
  return Object.freeze({ estimator: r.estimator, probabilities: Object.freeze(probabilities),
    trainManifestSha256: r.trainManifestSha256, labelRuleSha256: r.labelRuleSha256 });
}
function priorBias(p: number): number {
  const q = Math.max(1e-6, Math.min(1 - 1e-6, p));
  return Math.fround(Math.log(q) - Math.log1p(-q));
}
function e64(value: unknown): LiveNetworkN2E64Binding {
  const r = record(value, ['modelSha256', 'preprocessVersion', 'language']);
  if (!sha(r.modelSha256) || !['zh', 'ja', 'en'].includes(r.language as string)) refuse();
  return Object.freeze({ modelSha256: r.modelSha256, preprocessVersion: string(r.preprocessVersion, 128), language: r.language as LiveNetworkN2E64Binding['language'] });
}
export function liveNetworkN2E64SourceVersion(binding: LiveNetworkN2E64Binding): string {
  return 'e64-nolex-v1:' + createHash('sha256').update(JSON.stringify(e64(binding)), 'utf8').digest('hex');
}
/** Legacy group constant stays four-wide. Only explicit profiles append owner groups. */
export function liveNetworkN2Groups(config: Pick<LiveNetworkN2Shape, 'taskFeedbackProfile' | 'physiologyProfile' | 'ambientProfile' | 'visualProfile'>): readonly LiveNetworkN2Group[] {
  if (Object.hasOwn(config, 'taskFeedbackProfile') && config.taskFeedbackProfile !== LIVE_NETWORK_N2_TASK_PROFILE) refuse();
  if (Object.hasOwn(config, 'physiologyProfile') && config.physiologyProfile !== LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE) refuse();
  if (Object.hasOwn(config, 'ambientProfile') && config.ambientProfile !== LIVE_NETWORK_N2_AMBIENT_PROFILE) refuse();
  if (Object.hasOwn(config, 'visualProfile') && config.visualProfile !== VISUAL_NEURAL_PROFILE) refuse();
  const groups: LiveNetworkN2Group[] = [...LIVE_NETWORK_N2_GROUPS];
  if (config.taskFeedbackProfile !== undefined) groups.push('T15');
  if (config.physiologyProfile !== undefined) groups.push('P16');
  if (config.ambientProfile !== undefined) groups.push('A12');
  if (config.visualProfile !== undefined) groups.push('V12');
  return groups.length === 4 ? LIVE_NETWORK_N2_GROUPS : Object.freeze(groups);
}
export function liveNetworkN2TensorLayout(config: LiveNetworkN2Shape): readonly LiveNetworkN2Tensor[] {
  const { hidden: H, projection: d, layers: L, gainMode } = shape(config);
  let offset = 0;
  const result: LiveNetworkN2Tensor[] = [];
  const add = (name: string, dimensions: readonly number[]) => {
    const length = dimensions.reduce((a, b) => a * b, 1);
    result.push(Object.freeze({ name, shape: Object.freeze([...dimensions]), offset, length })); offset += length;
  };
  for (const group of liveNetworkN2Groups(config)) {
    const p = `groups.${group}.`;
    add(p + 'weight', [d, 2 * LIVE_NETWORK_N2_DIMENSIONS[group] + 2]); add(p + 'bias', [d]); add(p + 'missing', [d]);
    if (gainMode === 'learned') {
      add(p + 'gainProjection', [d]); add(p + 'gainHidden', [H]);
      for (const name of ['gainAgeKnown', 'gainObservedFraction', 'gainBias']) add(p + name, [1]);
    }
  }
  add('gap.weight', [d, 1]); add('gap.bias', [d]);
  for (let l = 0; l < L; l++) {
    const p = `layers.${l}.`;
    add(p + 'weight_ih', [3 * H, l === 0 ? d : H]); add(p + 'weight_hh', [3 * H, H]);
    add(p + 'bias_ih', [3 * H]); add(p + 'bias_hh', [3 * H]); add(p + 'tauMs', [H]);
  }
  add('heads.weight', [7, H]); add('heads.bias', [7]);
  return Object.freeze(result);
}

export function loadLiveNetworkN2(manifest: unknown, bytes: Uint8Array, expectedSha256: string): LiveNetworkN2Weights {
  const r = record(manifest);
  if (r.format !== LIVE_NETWORK_N2_FORMAT && r.format !== LIVE_NETWORK_N2_PRIOR_FORMAT) refuse();
  record(r, ['format', 'hidden', 'projection', 'layers', 'gainMode', 'sourceVersions', 'e64Binding', 'weightsSha256',
    ...(r.format === LIVE_NETWORK_N2_PRIOR_FORMAT ? ['readoutBaseline'] : []),
    ...(Object.hasOwn(r, 'measurementProfile') ? ['measurementProfile'] : []),
    ...(Object.hasOwn(r, 'inputUnits') ? ['inputUnits'] : []),
    ...(Object.hasOwn(r, 'taskFeedbackProfile') ? ['taskFeedbackProfile'] : []),
    ...(Object.hasOwn(r, 'physiologyProfile') ? ['physiologyProfile', 'physiologyMaxAgeMs'] : []),
    ...(Object.hasOwn(r, 'ambientProfile') ? ['ambientProfile'] : []),
    ...(Object.hasOwn(r, 'visualProfile') ? ['visualProfile'] : []),
    ...(Object.hasOwn(r, 'physiologyValueAblation') ? ['physiologyValueAblation'] : []),
    ...(Object.hasOwn(r, 'transitionProfile') ? ['transitionProfile'] : []),
    ...(Object.hasOwn(r, 'writeProfile') ? ['writeProfile'] : [])]);
  if (Object.hasOwn(r, 'measurementProfile') && r.measurementProfile !== LIVE_NETWORK_N2_MEASUREMENT_PROFILE) refuse();
  if (Object.hasOwn(r, 'inputUnits') && r.inputUnits !== LIVE_N2_INPUT_UNITS) refuse();
  if (Object.hasOwn(r, 'transitionProfile') && r.transitionProfile !== LIVE_NETWORK_N2_TRANSITION_PROFILE) refuse();
  if (Object.hasOwn(r, 'physiologyProfile') && r.physiologyMaxAgeMs !== 30_000) refuse();
  if (Object.hasOwn(r, 'physiologyValueAblation') && (r.physiologyValueAblation !== LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION
    || r.physiologyProfile !== LIVE_NETWORK_N2_PHYSIOLOGY_PROFILE)) refuse();
  if ((Object.hasOwn(r, 'physiologyProfile') || Object.hasOwn(r, 'ambientProfile') || Object.hasOwn(r, 'visualProfile'))
    && r.measurementProfile !== LIVE_NETWORK_N2_MEASUREMENT_PROFILE) refuse();
  const baseline = r.format === LIVE_NETWORK_N2_PRIOR_FORMAT ? readoutBaseline(r.readoutBaseline) : null;
  if (!sha(expectedSha256) || r.weightsSha256 !== expectedSha256
    || !(bytes instanceof Uint8Array) || isProxy(bytes)) refuse();
  const config = shape({ hidden: r.hidden, projection: r.projection, layers: r.layers, gainMode: r.gainMode,
    ...(Object.hasOwn(r, 'taskFeedbackProfile') ? { taskFeedbackProfile: r.taskFeedbackProfile } : {}),
    ...(Object.hasOwn(r, 'physiologyProfile') ? { physiologyProfile: r.physiologyProfile } : {}),
    ...(Object.hasOwn(r, 'ambientProfile') ? { ambientProfile: r.ambientProfile } : {}),
    ...(Object.hasOwn(r, 'visualProfile') ? { visualProfile: r.visualProfile } : {}) });
  if (Object.hasOwn(r, 'writeProfile') && (r.writeProfile !== LIVE_NETWORK_N2_WRITE_PROFILE
      || config.layers !== 1 || config.hidden < 2 || config.hidden % 2 !== 0
      || config.taskFeedbackProfile !== LIVE_NETWORK_N2_TASK_PROFILE
      || r.measurementProfile !== LIVE_NETWORK_N2_MEASUREMENT_PROFILE)) refuse();
  const names = liveNetworkN2Groups(config), versions = record(r.sourceVersions, names);
  const sourceVersions = Object.freeze(Object.fromEntries(names.map(g => [g, string(versions[g])])) as LiveNetworkN2Sources);
  if (config.taskFeedbackProfile !== undefined && sourceVersions.T15 !== LIVE_NETWORK_N2_TASK_SOURCE_VERSION) refuse();
  if (config.physiologyProfile !== undefined && sourceVersions.P16 !== LIVE_NETWORK_N2_PHYSIOLOGY_SOURCE) refuse();
  if (config.ambientProfile !== undefined && sourceVersions.A12 !== LIVE_NETWORK_N2_AMBIENT_SOURCE) refuse();
  if (config.visualProfile !== undefined && sourceVersions.V12 !== VISUAL_NEURAL_SOURCE_VERSION) refuse();
  const binding = r.e64Binding === null ? null : e64(r.e64Binding);
  if (binding !== null && sourceVersions.E64 !== liveNetworkN2E64SourceVersion(binding)) refuse();
  const layout = liveNetworkN2TensorLayout(config), total = layout.at(-1)!.offset + layout.at(-1)!.length;
  if (bytes.byteLength !== total * 4 || createHash('sha256').update(bytes).digest('hex') !== expectedSha256) refuse();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), tensors = new Map<string, Float64Array>();
  for (const item of layout) {
    const values = new Float64Array(item.length);
    for (let i = 0; i < values.length; i++) {
      const v = view.getFloat32(4 * (item.offset + i), true);
      if (!Number.isFinite(v) || (item.name.endsWith('.tauMs') && (v < LIVE_NETWORK_N2_LIMITS.tauMinMs || v > LIVE_NETWORK_N2_LIMITS.tauMaxMs))) refuse();
      values[i] = v;
    }
    tensors.set(item.name, values);
  }
  const get = (name: string) => tensors.get(name)!;
  const groups = Object.fromEntries(names.map(g => [g, Object.freeze(Object.fromEntries(
    layout.filter(t => t.name.startsWith(`groups.${g}.`)).map(t => [t.name.slice(`groups.${g}.`.length), get(t.name)])))])) as Record<LiveNetworkN2Group, GroupTensors>;
  const layers = Array.from({ length: config.layers }, (_, l) => Object.freeze(Object.fromEntries(
    ['weight_ih', 'weight_hh', 'bias_ih', 'bias_hh', 'tauMs'].map(k => [k, get(`layers.${l}.${k}`)]))) as LayerTensors);
  const headBias = get('heads.bias');
  if (baseline !== null && baseline.probabilities.some((p, i) => !Object.is(headBias[i], priorBias(p)))) refuse();
  const weights: LiveNetworkN2Weights = Object.freeze({ format: r.format, ...config, sourceVersions,
    e64Binding: binding, sha256: expectedSha256, rest: Object.freeze(Array.from(headBias, sigmoid)),
    ...(baseline === null ? {} : { readoutBaseline: baseline }),
    ...(r.measurementProfile === LIVE_NETWORK_N2_MEASUREMENT_PROFILE ? { measurementProfile: r.measurementProfile } : {}),
    ...(r.inputUnits === LIVE_N2_INPUT_UNITS ? { inputUnits: r.inputUnits } : {}),
    ...(config.physiologyProfile === undefined ? {} : { physiologyMaxAgeMs: 30_000 }),
    ...(r.physiologyValueAblation === LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION
      ? { physiologyValueAblation: r.physiologyValueAblation } : {}),
    ...(r.transitionProfile === LIVE_NETWORK_N2_TRANSITION_PROFILE ? { transitionProfile: r.transitionProfile } : {}),
    ...(r.writeProfile === LIVE_NETWORK_N2_WRITE_PROFILE ? { writeProfile: r.writeProfile } : {}) });
  loaded.set(weights, Object.freeze({ groups: Object.freeze(groups), layers: Object.freeze(layers),
    gapWeight: get('gap.weight'), gapBias: get('gap.bias'), headWeight: get('heads.weight'), headBias }));
  return weights;
}
/** Read the already advanced native representation without a clock, forward step or event consumption.
 * The caller still binds this snapshot to its original current cycle and goal. */
export function readLiveNetworkN2Hidden(weights: LiveNetworkN2Weights,
  session: LiveNetworkN2Session): LiveNetworkN2HiddenRead | null {
  if (!loaded.has(weights) || owners.get(session) !== weights) return null;
  if (session.mode !== 'live') return null;
  return Object.freeze({ atMs: session.atMs, weightsSha256: weights.sha256, topHidden: session.hidden.at(-1)! });
}
function owned(weights: LiveNetworkN2Weights, value: LiveNetworkN2Session, windows?: MeasurementWindows,
  arrivals?: SourceArrivals): LiveNetworkN2Session {
  const session = Object.freeze(value); owners.set(session, weights);
  if (windows !== undefined) measurementWindows.set(session, windows);
  if (arrivals !== undefined) sourceArrivals.set(session, arrivals);
  return session;
}
export function startLiveNetworkN2(weights: LiveNetworkN2Weights, startMs: number): LiveNetworkN2Session {
  if (!loaded.has(weights) || !time(startMs)) refuse();
  return owned(weights, { hidden: Object.freeze(Array.from({ length: weights.layers }, () => Object.freeze(new Array<number>(weights.hidden).fill(0)))),
    atMs: startMs, lastEventMs: startMs, lastExternalMs: startMs, predictions: weights.rest,
    excessRaw: Object.freeze(new Array<number>(7).fill(0)), excess: Object.freeze([0, 0, 0]),
    modulation: LIVE_AFFECT_NEUTRAL_MODULATION, mode: 'live', quietStreak: 0, activeStreak: 0, fallback: null,
    ...(weights.measurementProfile === undefined ? {} : { measurementReports: Object.freeze([]) }) },
  weights.measurementProfile === undefined ? undefined : Object.freeze({}),
  weights.writeProfile === undefined ? undefined : Object.freeze({}));
}
function fallback(session: LiveNetworkN2Session, reason: 'numeric', atMs: number): LiveNetworkN2Session {
  return owned(owners.get(session)!, { ...session, atMs, mode: 'fallback', modulation: LIVE_AFFECT_NEUTRAL_MODULATION,
    fallback: Object.freeze({ reason, sinceMs: atMs }) }, measurementWindows.get(session), sourceArrivals.get(session));
}
export function failLiveNetworkN2(session: LiveNetworkN2Session, atMs: number): LiveNetworkN2Session {
  return session.mode === 'fallback' ? session
    : fallback(session, 'numeric', time(atMs) ? Math.max(session.atMs, atMs) : session.atMs);
}
function finite(x: number): number { if (!Number.isFinite(x)) refuse(); return x; }
function dot(w: Float64Array, offset: number, x: ArrayLike<number>): number {
  let result = 0; for (let i = 0; i < x.length; i++) result += w[offset + i]! * x[i]!;
  return finite(result);
}
function decay(t: Tensors, hidden: Float64Array[], dt: number): void {
  for (let l = 0; l < hidden.length; l++) for (let i = 0; i < hidden[l]!.length; i++)
    hidden[l]![i] = finite(hidden[l]![i]! * Math.exp(-dt / t.layers[l]!.tauMs[i]!));
}
/** P16 inputs retain the owner's units. This fixed preprocessing is not a sensor calibration. */
export function scaleLiveNetworkN2OwnerValue(group: 'P16' | 'A12' | 'V12', index: number, value: number, known: boolean): number {
  if ((group !== 'P16' && group !== 'A12' && group !== 'V12') || !Number.isInteger(index) || index < 0 || index >= LIVE_NETWORK_N2_DIMENSIONS[group]
    || typeof known !== 'boolean' || !Number.isFinite(value)) refuse();
  if (!known) return 0;
  if (group === 'V12') {
    if (value < (index >= 7 && index <= 10 ? -1 : 0) || value > 1) refuse();
    return value;
  }
  if (group === 'A12') { if (value < 0 || value > 1) refuse(); return value; }
  if (index === 2 || index === 3) { if (value < -1 || value > 1) refuse(); return value; }
  const maximum = index === 6 ? 86400 : [7, 9, 11].includes(index) ? 43200 : index === 10 ? 200000 : null;
  if (maximum !== null) { if (value < 0) refuse(); return Math.min(1, Math.log1p(value) / Math.log1p(maximum)); }
  if (value < 0 || value > 1 || (index >= 12 && value !== 0 && value !== 1)) refuse();
  return value;
}
/** Same physical sample identity is separate from transport record identity and age.
 * Only this opt-in profile uses the bounded RAM window; original event arithmetic is unchanged. */
function alignMeasurements(weights: LiveNetworkN2Weights, event: LiveNetworkN2Event, windows: MeasurementWindows):
  Readonly<{ event: LiveNetworkN2Event | null; windows: MeasurementWindows; reports: readonly LiveNetworkN2MeasurementReport[] }> {
  const raw = record(event.groups), names = Object.keys(raw);
  if (names.length === 0 || names.some(k => !liveNetworkN2Groups(weights).includes(k as LiveNetworkN2Group))) refuse();
  const groups: Partial<Record<LiveNetworkN2Group, LiveNetworkN2Observation>> = {};
  const next = { ...windows }, reports: LiveNetworkN2MeasurementReport[] = [];
  for (const g of liveNetworkN2Groups(weights)) {
    if (!Object.hasOwn(raw, g)) continue;
    const measured = g === 'B12' || g === 'D6' || g === 'P16' || g === 'A12' || g === 'V12';
    const r = record(raw[g], ['sourceVersion', 'values', 'mask', 'ageMs', ...(measured ? ['measurement'] : [])]);
    const n = LIVE_NETWORK_N2_DIMENSIONS[g];
    if (r.sourceVersion !== weights.sourceVersions[g] || (g === 'E64' && weights.e64Binding === null)
      || (r.ageMs !== null && !time(r.ageMs)) || !Array.isArray(r.values) || isProxy(r.values) || r.values.length !== n
      || !Array.isArray(r.mask) || isProxy(r.mask) || r.mask.length !== n) refuse();
    const values: number[] = [], mask: boolean[] = [];
    for (let i = 0; i < n; i++) {
      const v: unknown = r.values[i], m: unknown = r.mask[i];
      if (typeof v !== 'number' || !Number.isFinite(v) || typeof m !== 'boolean') refuse();
      if (g === 'P16' || g === 'A12' || g === 'V12') scaleLiveNetworkN2OwnerValue(g, i, v, m);
      values.push(v); mask.push(m);
    }
    const observation: LiveNetworkN2Observation = { sourceVersion: r.sourceVersion as string, values, mask, ageMs: r.ageMs as number | null };
    if (!measured) { groups[g] = observation; continue; }
    const identity = record(r.measurement, ['sourceEpoch', 'sampleSeq']);
    const sourceEpoch = string(identity.sourceEpoch, 128), seq = identity.sampleSeq;
    if (typeof seq !== 'number' || !Number.isSafeInteger(seq) || seq < 0) refuse();
    const old = next[g];
    if (old !== undefined && old.sourceEpoch !== sourceEpoch) refuse();
    let status: LiveNetworkN2MeasurementReport['status'] = 'new';
    if (old !== undefined && old.high - seq >= MEASUREMENT_WINDOW) status = 'out_of_window';
    else if (old !== undefined && seq <= old.high && (old.seen & (1n << BigInt(old.high - seq))) !== 0n) {
      const prior = old.samples.get(seq)!;
      if (values.some((v, i) => v !== prior.values[i]) || mask.some((v, i) => v !== prior.mask[i])) refuse();
      status = 'duplicate';
    } else {
      const high = old === undefined ? seq : Math.max(seq, old.high);
      const shift = old === undefined ? MEASUREMENT_WINDOW : high - old.high;
      const seen = ((old === undefined || shift >= MEASUREMENT_WINDOW ? 0n : old.seen << BigInt(shift))
        | (1n << BigInt(high - seq))) & MEASUREMENT_BITS;
      const samples = new Map<number, SamplePayload>();
      if (old !== undefined) for (const [id, payload] of old.samples) if (high - id < MEASUREMENT_WINDOW) samples.set(id, payload);
      samples.set(seq, Object.freeze({ values: Object.freeze(values), mask: Object.freeze(mask) }));
      next[g] = Object.freeze({ sourceEpoch, high, seen, samples });
      groups[g] = observation;
    }
    reports.push(Object.freeze({ group: g, sourceEpoch, sampleSeq: seq, arrivalMs: event.arrivalMs,
      ageMs: r.ageMs as number | null, status }));
  }
  return { event: Object.keys(groups).length === 0 ? null : { ...event, groups },
    windows: Object.freeze(next), reports: Object.freeze(reports) };
}
function project(weights: LiveNetworkN2Weights, t: Tensors, event: LiveNetworkN2Event, top: Float64Array, gapMs: number,
  acousticValueControl?: 'zero-scaled-v1'): Float64Array {
  const groups = record(event.groups), names = Object.keys(groups), d = weights.projection;
  if (names.length === 0 || names.some(k => !liveNetworkN2Groups(weights).includes(k as LiveNetworkN2Group))) refuse();
  const sum = new Float64Array(d);
  for (const g of liveNetworkN2Groups(weights)) {
    const gt = t.groups[g]!;
    if (!Object.hasOwn(groups, g)) { for (let j = 0; j < d; j++) sum[j] = sum[j]! + gt.missing[j]!; continue; }
    const r = record(groups[g], ['sourceVersion', 'values', 'mask', 'ageMs']), n = LIVE_NETWORK_N2_DIMENSIONS[g];
    if (r.sourceVersion !== weights.sourceVersions[g] || (g === 'E64' && weights.e64Binding === null)
      || (r.ageMs !== null && !time(r.ageMs)) || !Array.isArray(r.values) || isProxy(r.values) || r.values.length !== n
      || !Array.isArray(r.mask) || isProxy(r.mask) || r.mask.length !== n) refuse();
    const x = new Float64Array(2 * n + 2); let observed = 0;
    for (let i = 0; i < n; i++) {
      const v: unknown = r.values[i], mask: unknown = r.mask[i];
      if (typeof v !== 'number' || !Number.isFinite(v) || typeof mask !== 'boolean') refuse();
      x[i] = g === 'P16' || g === 'A12' || g === 'V12' ? scaleLiveNetworkN2OwnerValue(g, i, v, mask)
        : weights.inputUnits === undefined ? (mask ? v : 0) : scaleN2MaskedValue(g, i, v, mask);
      // Ablate only the validated/scaled value; original evidence, mask, age and freshness stay intact.
      if (g === 'P16' && weights.physiologyValueAblation === LIVE_NETWORK_N2_PHYSIOLOGY_VALUE_ABLATION) x[i] = 0;
      if ((g === 'B12' || g === 'D6') && acousticValueControl === 'zero-scaled-v1') x[i] = 0;
      x[n + i] = Number(mask); observed += Number(mask);
    }
    const ageKnown = Number(r.ageMs !== null); x[2 * n] = r.ageMs === null ? 0 : phi(r.ageMs as number); x[2 * n + 1] = ageKnown;
    const p = new Float64Array(d);
    for (let j = 0; j < d; j++) p[j] = finite(dot(gt.weight, j * x.length, x) + gt.bias[j]!);
    const gain = weights.gainMode === 'fixed' ? 1 : 2 * sigmoid(finite(dot(gt.gainProjection!, 0, p)
      + dot(gt.gainHidden!, 0, top) + gt.gainAgeKnown![0]! * ageKnown + gt.gainObservedFraction![0]! * observed / n + gt.gainBias![0]!));
    for (let j = 0; j < d; j++) sum[j] = sum[j]! + gain * p[j]!;
  }
  for (let j = 0; j < d; j++) sum[j] = finite(sum[j]! + t.gapWeight[j]! * phi(gapMs) + t.gapBias[j]!);
  if (weights.transitionProfile === LIVE_NETWORK_N2_TRANSITION_PROFILE) {
    // Algebraically x/sqrt(1+mean(x^2)); scale first to avoid finite x^2 overflow.
    let scale = 1;
    for (const value of sum) scale = Math.max(scale, Math.abs(value));
    let squares = 0;
    for (const value of sum) squares += (value / scale) ** 2;
    const denominator = Math.sqrt((1 / scale) ** 2 + squares / d);
    for (let j = 0; j < d; j++) sum[j] = finite((sum[j]! / scale) / denominator);
  }
  return sum;
}
function step(weights: LiveNetworkN2Weights, t: Tensors, hidden: Float64Array[], input: Float64Array, write?: SourceWrite): Float64Array[] {
  const H = weights.hidden, result: Float64Array[] = []; let x = input;
  for (let l = 0; l < weights.layers; l++) {
    const w = t.layers[l]!, old = hidden[l]!, next = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      const affine = (gate: number, recurrent: boolean) => {
        const row = gate * H + i;
        return finite(recurrent ? dot(w.weight_hh, row * H, old) + w.bias_hh[row]!
          : dot(w.weight_ih, row * x.length, x) + w.bias_ih[row]!);
      };
      const r = sigmoid(finite(affine(0, false) + affine(0, true)));
      const z = sigmoid(finite(affine(1, false) + affine(1, true)));
      const n = Math.tanh(finite(affine(2, false) + r * affine(2, true)));
      if (write !== undefined && !write.initial && i < H / 2) {
        const amount = -Math.expm1(-(1 - z) * write.elapsedMs / w.tauMs[i]!);
        next[i] = finite(old[i]! + amount * (n - old[i]!));
      } else next[i] = finite((1 - z) * n + z * old[i]!);
    }
    result.push(next); x = next;
  }
  return result;
}
export function readLiveNetworkN2(weights: LiveNetworkN2Weights, session: LiveNetworkN2Session, toMs: number,
  events: readonly LiveNetworkN2Event[], acousticValueControl?: 'zero-scaled-v1'): Readonly<{ session: LiveNetworkN2Session; modulation: DecisionModulation }> {
  const out = (value: LiveNetworkN2Session) => Object.freeze({ session: value, modulation: value.modulation });
  if (session.mode === 'fallback') return out(time(toMs) && toMs >= session.atMs
    ? owned(owners.get(session)!, { ...session, atMs: toMs }, measurementWindows.get(session), sourceArrivals.get(session)) : session);
  try {
    const t = loaded.get(weights);
    if (acousticValueControl !== undefined && (acousticValueControl !== 'zero-scaled-v1' || weights.inputUnits !== LIVE_N2_INPUT_UNITS
      || weights.measurementProfile !== LIVE_NETWORK_N2_MEASUREMENT_PROFILE)) refuse();
    if (t === undefined || owners.get(session) !== weights || !time(toMs) || toMs < session.atMs
      || !Array.isArray(events) || isProxy(events) || events.length > LIVE_NETWORK_N2_LIMITS.events) refuse();
    let hidden: Float64Array[] = session.hidden.map(h => Float64Array.from(h));
    let at = session.atMs;
    let lastArrival = at, windows = measurementWindows.get(session), arrivals = sourceArrivals.get(session);
    if (weights.writeProfile !== undefined && arrivals === undefined) refuse();
    const aligned = weights.measurementProfile !== undefined, reports: LiveNetworkN2MeasurementReport[] = [];
    if (aligned && windows === undefined) refuse();
    let { lastEventMs, lastExternalMs } = session;
    for (const event of events) {
      const e = record(event, ['arrivalMs', 'externalStimulus', 'groups']);
      if (!time(e.arrivalMs) || e.arrivalMs < lastArrival || e.arrivalMs > toMs || typeof e.externalStimulus !== 'boolean') refuse();
      if (e.externalStimulus && Object.keys(record(e.groups)).every(g => g === 'P16' || g === 'A12' || g === 'V12')) refuse();
      lastArrival = e.arrivalMs;
      let accepted = event;
      if (aligned) {
        const filtered = alignMeasurements(weights, event, windows!);
        windows = filtered.windows; reports.push(...filtered.reports);
        if (filtered.event === null) continue;
        accepted = filtered.event;
      }
      decay(t, hidden, e.arrivalMs - at);
      const x = project(weights, t, accepted, hidden.at(-1)!, e.arrivalMs - lastEventMs, acousticValueControl);
      const timing = arrivals === undefined ? undefined : sourceWrite(weights, accepted, arrivals);
      hidden = step(weights, t, hidden, x, timing?.write);
      if (timing !== undefined) arrivals = timing.arrivals;
      at = lastEventMs = e.arrivalMs;
      if (e.externalStimulus) lastExternalMs = e.arrivalMs;
    }
    decay(t, hidden, toMs - at);
    const top = hidden.at(-1)!, predictions: number[] = [], excessRaw: number[] = [];
    for (let k = 0; k < 7; k++) {
      const a = dot(t.headWeight, k * weights.hidden, top), p = sigmoid(finite(t.headBias[k]! + a));
      predictions.push(p); excessRaw.push(a > 0 ? finite(p * -Math.expm1(-a)) : 0);
    }
    const quiet = toMs - lastExternalMs, { holdMs, quietMs } = LIVE_NETWORK_N2_LIMITS;
    const ceiling = quiet <= holdMs ? 1 : quiet >= quietMs ? 0 : (quietMs - quiet) / (quietMs - holdMs);
    const excess = READOUT.map(k => Math.min(excessRaw[k]!, ceiling));
    const target = liveAffectModulation({ arousal: excess[0]!, pressure: excess[1]!, doubt: excess[2]! });
    const modulation = Object.freeze(Object.fromEntries((Object.keys(target) as (keyof DecisionModulation)[]).map(k =>
      [k, session.modulation[k] + Math.max(-LIVE_AFFECT_LIMITS.excursion, Math.min(LIVE_AFFECT_LIMITS.excursion, target[k] - session.modulation[k]))])) as Record<keyof DecisionModulation, number>);
    return out(owned(weights, { ...session, hidden: Object.freeze(hidden.map(h => Object.freeze(Array.from(h)))), atMs: toMs,
      lastEventMs, lastExternalMs, predictions: Object.freeze(predictions), excessRaw: Object.freeze(excessRaw), excess: Object.freeze(excess),
      modulation, ...(aligned ? { measurementReports: Object.freeze(reports) } : {}) }, windows, arrivals));
  } catch { return out(failLiveNetworkN2(session, toMs)); }
}
export function settleLiveNetworkN2(session: LiveNetworkN2Session, round: Readonly<{ neutralChoice: DecisionOption | null;
  choice: DecisionOption | null }>): LiveNetworkN2Session {
  if (session.mode === 'fallback') return session;
  try {
    const r = record(round, ['neutralChoice', 'choice']);
    const known = (v: unknown) => v === null || OPTIONS.includes(v as DecisionOption);
    if (!known(r.choice) || !known(r.neutralChoice) || (r.choice === null) !== (r.neutralChoice === null)) refuse();
    if (r.choice === null || r.neutralChoice === null) return session;
    // Choice bias is an observation, not evidence of a numerical failure. No automatic rearm or threshold.
    const quietStreak = !QUIET.includes(r.neutralChoice as DecisionOption) && QUIET.includes(r.choice as DecisionOption)
      ? Math.min(Number.MAX_SAFE_INTEGER, session.quietStreak + 1) : 0;
    const activeStreak = QUIET.includes(r.neutralChoice as DecisionOption) && !QUIET.includes(r.choice as DecisionOption)
      ? Math.min(Number.MAX_SAFE_INTEGER, session.activeStreak + 1) : 0;
    return owned(owners.get(session)!, { ...session, quietStreak, activeStreak },
      measurementWindows.get(session), sourceArrivals.get(session));
  } catch { return failLiveNetworkN2(session, session.atMs); }
}
export function chooseLiveAffectN2(session: LiveNetworkN2Session | null): Readonly<{ source: 'network' | 'neutral'; modulation: DecisionModulation }> {
  return session !== null && session.mode === 'live' ? Object.freeze({ source: 'network', modulation: session.modulation })
    : Object.freeze({ source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
}
