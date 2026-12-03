/** Pure candidate-conditioned task and continuous-physiology value. No payload,
 * choice, clock, ownership grant, event consumption or sleep transition is created. */
import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from './cognitive-decision-codec.ts';
import { captureActionValueGoal } from './cognitive-action-value.ts';
import type { ActionValueGoal } from './cognitive-action-value.ts';
import type { LiveNetworkN2HiddenRead } from './affect-live-network-n2.ts';

export const ACTION_VALUE_V2_FORMAT = 'cognitive-action-value-v2';
export const ACTION_VALUE_V2_CONTINUATION_PROFILE = 'future-goals-20m-v1';
export const ACTION_VALUE_V2_FATIGUE_TARGET = 'continuous-physiology-fatigue-v1';
export const ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE = 'available-act-kind-v1';
export const ACTION_VALUE_V2_ACT_KINDS = Object.freeze(['READ_MAIL', 'RETAIN_OTHER', 'ENTER_SLEEP'] as const);
export type ActionValueV2Candidate = Readonly<{ option: DecisionOption; act: typeof ACTION_VALUE_V2_ACT_KINDS[number] | null }>;
export type ActionValueV2Context = Readonly<{ goal: ActionValueGoal | null; candidates: readonly ActionValueV2Candidate[] }>;
export type ActionValueV2Manifest = Readonly<{
  format: typeof ACTION_VALUE_V2_FORMAT; hidden: number; bottleneck: number; goalSchema: 'task-goal4-v1';
  candidateProfile: 'act-kind-v1' | 'act-kind-collapsed-v1' | typeof ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE;
  taskTarget: Readonly<{ kind: 'same-goal-monte-carlo'; halfLifeMs: 60000; targetScale: 1 }>;
  physiologyTarget: Readonly<{ kind: 'continuous-physiology-v1' | typeof ACTION_VALUE_V2_FATIGUE_TARGET; halfLifeMs: 1200000; horizonMs: 2400000; targetScale: 2 }>;
  supportedTaskOptions: readonly DecisionOption[]; supportedPhysiologyOptions: readonly DecisionOption[];
  continuationTaskProfile?: typeof ACTION_VALUE_V2_CONTINUATION_PROFILE;
  supportedContinuationOptions?: readonly DecisionOption[];
  backbone: Readonly<{ format: 'affect-live-n2' | 'affect-live-n2-prior-v1'; physiologyProfile: 'P16-v1';
    manifestSha256: string; weightsSha256: string }>;
  weightsSha256: string;
}>;
export type ActionValueV2Weights = Readonly<{ sha256: string; manifest: ActionValueV2Manifest }>;
export type ActionValueV2Read = Readonly<{ task: DecisionVector | null; physiology: DecisionVector;
  continuation?: DecisionVector; combined: DecisionVector }>;
export type ActionValueV2Tensor = Readonly<{ name: string; shape: readonly number[]; offset: number; length: number }>;
const tensors = new WeakMap<ActionValueV2Weights, readonly Float64Array[]>();
function fail(): never { throw new Error('ACTION_VALUE_V2_INPUT'); }
function record(v: unknown, names: readonly string[]): Record<string, unknown> {
  if (v === null || typeof v !== 'object' || Array.isArray(v) || isProxy(v)) fail();
  const p = Object.getPrototypeOf(v), ds = Object.getOwnPropertyDescriptors(v), keys = Reflect.ownKeys(ds);
  if ((p !== null && p !== Object.prototype) || keys.length !== names.length
    || keys.some(k => typeof k !== 'string' || !names.includes(k) || !Object.hasOwn(ds[k]!, 'value'))) fail();
  return v as Record<string, unknown>;
}
function array(v: unknown, max: number): readonly unknown[] {
  if (!Array.isArray(v) || isProxy(v) || v.length > max || Reflect.ownKeys(v).length !== v.length + 1) fail();
  for (let i = 0; i < v.length; i++) if (!Object.hasOwn(Object.getOwnPropertyDescriptor(v, String(i)) ?? {}, 'value')) fail();
  return v;
}
function number(v: unknown, lo = -Infinity, hi = Infinity): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) fail(); return v;
}
function integer(v: unknown, lo: number, hi: number): number {
  const x = number(v, lo, hi); if (!Number.isSafeInteger(x)) fail(); return x;
}
function sha(v: unknown): string { if (typeof v !== 'string' || !/^[0-9a-f]{64}$/.test(v)) fail(); return v; }
function options(v: unknown, nonempty: boolean): readonly DecisionOption[] {
  const raw = array(v, 7), ordered = DECISION_OPTIONS.filter(k => raw.includes(k));
  if ((nonempty && ordered.length === 0) || ordered.length !== raw.length || ordered.some((k, i) => k !== raw[i])) fail();
  return Object.freeze(ordered);
}
export function actionValueV2TensorLayout(hidden: number, bottleneck: number,
  continuationTaskProfile?: typeof ACTION_VALUE_V2_CONTINUATION_PROFILE): readonly ActionValueV2Tensor[] {
  integer(hidden, 1, 1024); integer(bottleneck, 1, 64);
  if (continuationTaskProfile !== undefined && continuationTaskProfile !== ACTION_VALUE_V2_CONTINUATION_PROFILE) fail();
  const outputs = continuationTaskProfile === undefined ? 2 : 3;
  let offset = 0;
  return Object.freeze(([['hidden.weight', [bottleneck, hidden + 15]], ['hidden.bias', [bottleneck]],
    ['out.weight', [outputs, bottleneck]], ['out.bias', [outputs]]] as const).map(([name, shape]) => {
    const length = shape.reduce((a, b) => a * b, 1), row = Object.freeze({ name, shape: Object.freeze([...shape]), offset, length });
    offset += length; return row;
  }));
}
export function loadActionValueV2(input: unknown, bytes: Uint8Array, expectedSha256: string): ActionValueV2Weights {
  const hasContinuation = input !== null && typeof input === 'object' && !isProxy(input)
    && Object.hasOwn(input, 'continuationTaskProfile');
  const r = record(input, ['format', 'hidden', 'bottleneck', 'goalSchema', 'candidateProfile', 'taskTarget',
    'physiologyTarget', 'supportedTaskOptions', 'supportedPhysiologyOptions', 'backbone', 'weightsSha256',
    ...(hasContinuation ? ['continuationTaskProfile', 'supportedContinuationOptions'] : [])]);
  if (hasContinuation && r.continuationTaskProfile !== ACTION_VALUE_V2_CONTINUATION_PROFILE) fail();
  const profile = hasContinuation ? ACTION_VALUE_V2_CONTINUATION_PROFILE : undefined;
  if (r.format !== ACTION_VALUE_V2_FORMAT || r.goalSchema !== 'task-goal4-v1'
    || !['act-kind-v1', 'act-kind-collapsed-v1', ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE].includes(r.candidateProfile as string)) fail();
  const task = record(r.taskTarget, ['kind', 'halfLifeMs', 'targetScale']);
  const physiology = record(r.physiologyTarget, ['kind', 'halfLifeMs', 'horizonMs', 'targetScale']);
  if (task.kind !== 'same-goal-monte-carlo' || task.halfLifeMs !== 60000 || task.targetScale !== 1
    || !['continuous-physiology-v1', ACTION_VALUE_V2_FATIGUE_TARGET].includes(physiology.kind as string) || physiology.halfLifeMs !== 1200000
    || physiology.horizonMs !== 2400000 || physiology.targetScale !== 2) fail();
  const b = record(r.backbone, ['format', 'physiologyProfile', 'manifestSha256', 'weightsSha256']);
  if (!['affect-live-n2', 'affect-live-n2-prior-v1'].includes(b.format as string) || b.physiologyProfile !== 'P16-v1') fail();
  const hidden = integer(r.hidden, 1, 1024), bottleneck = integer(r.bottleneck, 1, 64), digest = sha(expectedSha256);
  if (r.weightsSha256 !== digest || !(bytes instanceof Uint8Array) || isProxy(bytes)
    || createHash('sha256').update(bytes).digest('hex') !== digest) fail();
  const layout = actionValueV2TensorLayout(hidden, bottleneck, profile);
  if (bytes.byteLength !== 4 * layout.reduce((n, x) => n + x.length, 0)) fail();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = layout.map(x => Float64Array.from({ length: x.length }, (_, i) => number(view.getFloat32(4 * (x.offset + i), true))));
  const manifest: ActionValueV2Manifest = Object.freeze({ format: ACTION_VALUE_V2_FORMAT, hidden, bottleneck,
    goalSchema: 'task-goal4-v1', candidateProfile: r.candidateProfile as ActionValueV2Manifest['candidateProfile'],
    taskTarget: Object.freeze({ kind: 'same-goal-monte-carlo', halfLifeMs: 60000, targetScale: 1 }),
    physiologyTarget: Object.freeze({ kind: physiology.kind as ActionValueV2Manifest['physiologyTarget']['kind'], halfLifeMs: 1200000, horizonMs: 2400000, targetScale: 2 }),
    supportedTaskOptions: options(r.supportedTaskOptions, false), supportedPhysiologyOptions: options(r.supportedPhysiologyOptions, true),
    ...(profile === undefined ? {} : { continuationTaskProfile: profile, supportedContinuationOptions: options(r.supportedContinuationOptions, true) }),
    backbone: Object.freeze({ format: b.format as ActionValueV2Manifest['backbone']['format'], physiologyProfile: 'P16-v1',
      manifestSha256: sha(b.manifestSha256), weightsSha256: sha(b.weightsSha256) }), weightsSha256: digest });
  const weights = Object.freeze({ sha256: digest, manifest }); tensors.set(weights, Object.freeze(values)); return weights;
}
/** The caller supplies only candidates already admitted by the original payload and mask checks. */
export function readActionValuesV2(weights: ActionValueV2Weights, input: LiveNetworkN2HiddenRead,
  context: ActionValueV2Context): ActionValueV2Read {
  const t = tensors.get(weights); if (t === undefined) fail();
  const h = record(input, ['atMs', 'weightsSha256', 'topHidden']); number(h.atMs, 0);
  if (h.weightsSha256 !== weights.manifest.backbone.weightsSha256) fail();
  const hidden = array(h.topHidden, weights.manifest.hidden).map(v => number(v));
  if (hidden.length !== weights.manifest.hidden) fail();
  const c = record(context, ['goal', 'candidates']), goal = c.goal === null ? null : captureActionValueGoal(c.goal);
  let candidates = array(c.candidates, 7);
  const seen = new Set<DecisionOption>();
  let availableAct: ActionValueV2Candidate['act'] = null;
  if (weights.manifest.candidateProfile === ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE) {
    // Validate and capture the entire current set before any shared encoding or value read.
    const captured: ActionValueV2Candidate[] = [];
    for (let i = 0; i < candidates.length; i++) {
      const r = record(candidates[i], ['option', 'act']), option = r.option as DecisionOption;
      if (!DECISION_OPTIONS.includes(option) || seen.has(option)
        || (option === 'ACT' ? !ACTION_VALUE_V2_ACT_KINDS.includes(r.act as typeof ACTION_VALUE_V2_ACT_KINDS[number]) : r.act !== null)) fail();
      seen.add(option); captured.push(Object.freeze({ option, act: r.act as ActionValueV2Candidate['act'] }));
    }
    candidates = Object.freeze(captured); seen.clear();
    availableAct = captured.find(row => row.option === 'ACT')?.act ?? null;
  }
  const zero = () => Object.fromEntries(DECISION_OPTIONS.map(o => [o, 0])) as Record<DecisionOption, number>;
  const task = zero(), physiology = zero(), combined = zero();
  const continuation = weights.manifest.continuationTaskProfile === undefined ? undefined : zero();
  const [w1, b1, w2, b2] = t as readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  for (const value of candidates) {
    const r = record(value, ['option', 'act']), option = r.option as DecisionOption;
    if (!DECISION_OPTIONS.includes(option) || seen.has(option)
      || (option === 'ACT' ? !ACTION_VALUE_V2_ACT_KINDS.includes(r.act as typeof ACTION_VALUE_V2_ACT_KINDS[number]) : r.act !== null)) fail();
    seen.add(option);
    const x = [...hidden, ...(goal?.values ?? [0, 0, 0, 0]), Number(goal !== null),
      ...DECISION_OPTIONS.map(o => Number(o === option)), ...ACTION_VALUE_V2_ACT_KINDS.map(k =>
        Number(weights.manifest.candidateProfile === 'act-kind-v1' && r.act === k
          || weights.manifest.candidateProfile === ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE && availableAct === k))];
    const mid = new Float64Array(weights.manifest.bottleneck);
    for (let i = 0; i < mid.length; i++) {
      let a = b1[i]!; for (let j = 0; j < x.length; j++) a += w1[i * x.length + j]! * x[j]!;
      mid[i] = Math.tanh(number(a));
    }
    const read = (row: number) => {
      let a = b2[row]!; for (let i = 0; i < mid.length; i++) a += w2[row * mid.length + i]! * mid[i]!;
      return Math.tanh(number(a));
    };
    if (goal !== null && weights.manifest.supportedTaskOptions.includes(option)) task[option] = read(0);
    if (weights.manifest.supportedPhysiologyOptions.includes(option)) physiology[option] = read(1);
    if (continuation !== undefined && weights.manifest.supportedContinuationOptions!.includes(option)) continuation[option] = read(2);
    const pair = task[option] + physiology[option];
    combined[option] = Math.max(-1, Math.min(1, continuation === undefined ? pair : pair + continuation[option]!));
  }
  return Object.freeze({ task: goal === null ? null : Object.freeze(task), physiology: Object.freeze(physiology),
    ...(continuation === undefined ? {} : { continuation: Object.freeze(continuation) }), combined: Object.freeze(combined) });
}
