import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from './cognitive-decision-codec.ts';
import type { LiveNetworkN2HiddenRead } from './affect-live-network-n2.ts';

/** Stateless option value. See research/affect-action-value-1/PROTOCOL.md. */
export const ACTION_VALUE_FORMAT = 'cognitive-action-value-v1';
export const ACTION_VALUE_GOAL_SCHEMA = 'task-goal4-v1';
export type ActionValueGoal = Readonly<{ id: string; revision: number;
  values: readonly [number, number, number, number] }>;
export type ActionValueManifest = Readonly<{ format: typeof ACTION_VALUE_FORMAT; hidden: number; bottleneck: number;
  goalSchema: typeof ACTION_VALUE_GOAL_SCHEMA; target: 'immediate' | 'monte-carlo'; halfLifeMs: 60000; targetScale: 1;
  supportedOptions: readonly DecisionOption[]; backbone: Readonly<{ format: 'affect-live-n2' | 'affect-live-n2-prior-v1';
    manifestSha256: string; weightsSha256: string }>; weightsSha256: string }>;
export type ActionValueWeights = Readonly<{ sha256: string; manifest: ActionValueManifest }>;
export type ActionValueTensor = Readonly<{ name: string; shape: readonly number[]; offset: number; length: number }>;
const tensors = new WeakMap<ActionValueWeights, readonly Float64Array[]>();
function fail(): never { throw new Error('ACTION_VALUE_INPUT'); }
function record(v: unknown, names: readonly string[]): Record<string, unknown> {
  if (v === null || typeof v !== 'object' || Array.isArray(v) || isProxy(v)) fail();
  const proto = Object.getPrototypeOf(v), ds = Object.getOwnPropertyDescriptors(v), keys = Reflect.ownKeys(v);
  if ((proto !== null && proto !== Object.prototype) || keys.length !== names.length
    || keys.some(k => typeof k !== 'string' || !names.includes(k) || !Object.hasOwn(ds[k]!, 'value'))) fail();
  return v as Record<string, unknown>;
}
function array(v: unknown, n: number): readonly unknown[] {
  if (!Array.isArray(v) || isProxy(v) || v.length !== n) fail();
  for (let i = 0; i < n; i++) if (!Object.hasOwn(Object.getOwnPropertyDescriptor(v, String(i)) ?? {}, 'value')) fail();
  return v;
}
function finite(v: unknown, lo = -Infinity, hi = Infinity): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) fail();
  return v;
}
function integer(v: unknown, lo: number, hi: number): number {
  const x = finite(v, lo, hi); if (!Number.isSafeInteger(x)) fail(); return x;
}
function digest(v: unknown): string { if (typeof v !== 'string' || !/^[0-9a-f]{64}$/.test(v)) fail(); return v; }
function label(v: unknown): string {
  if (typeof v !== 'string' || v.length === 0 || Buffer.byteLength(v, 'utf8') > 256 || v.includes('\0')) fail();
  return v;
}
export function captureActionValueGoal(input: unknown): ActionValueGoal {
  const r = record(input, ['id', 'revision', 'values']), v = array(r.values, 4);
  if (v[0] !== -1 && v[0] !== 1) fail();
  const values = Object.freeze([v[0], finite(v[1], 0, 1), finite(v[2], 0, 1), finite(v[3], 0, 1)] as const);
  return Object.freeze({ id: label(r.id), revision: integer(r.revision, 0, Number.MAX_SAFE_INTEGER), values });
}
export function actionValueTensorLayout(hidden: number, bottleneck: number): readonly ActionValueTensor[] {
  integer(hidden, 1, 1024); integer(bottleneck, 1, 64);
  const result: ActionValueTensor[] = []; let offset = 0;
  for (const [name, shape] of [['hidden.weight', [bottleneck, hidden + 4]], ['hidden.bias', [bottleneck]],
    ['out.weight', [7, bottleneck]], ['out.bias', [7]]] as const) {
    const length = shape.reduce((a, b) => a * b, 1);
    result.push(Object.freeze({ name, shape: Object.freeze([...shape]), offset, length })); offset += length;
  }
  return Object.freeze(result);
}
export function loadActionValue(input: unknown, bytes: Uint8Array, expectedSha256: string): ActionValueWeights {
  const r = record(input, ['format', 'hidden', 'bottleneck', 'goalSchema', 'target', 'halfLifeMs', 'targetScale',
    'supportedOptions', 'backbone', 'weightsSha256']);
  if (r.format !== ACTION_VALUE_FORMAT || r.goalSchema !== ACTION_VALUE_GOAL_SCHEMA
    || (r.target !== 'immediate' && r.target !== 'monte-carlo') || r.halfLifeMs !== 60000 || r.targetScale !== 1) fail();
  const hidden = integer(r.hidden, 1, 1024), bottleneck = integer(r.bottleneck, 1, 64);
  if (!Array.isArray(r.supportedOptions) || isProxy(r.supportedOptions)
    || r.supportedOptions.length < 1 || r.supportedOptions.length > 7) fail();
  const options = array(r.supportedOptions, r.supportedOptions.length);
  const canonical = DECISION_OPTIONS.filter(o => options.includes(o));
  if (canonical.length !== options.length || canonical.some((o, i) => options[i] !== o)) fail();
  const b = record(r.backbone, ['format', 'manifestSha256', 'weightsSha256']);
  if (b.format !== 'affect-live-n2' && b.format !== 'affect-live-n2-prior-v1') fail();
  const backbone = Object.freeze({ format: b.format, manifestSha256: digest(b.manifestSha256), weightsSha256: digest(b.weightsSha256) });
  const sha = digest(expectedSha256);
  if (r.weightsSha256 !== sha || !(bytes instanceof Uint8Array) || isProxy(bytes)
    || createHash('sha256').update(bytes).digest('hex') !== sha) fail();
  const layout = actionValueTensorLayout(hidden, bottleneck);
  if (bytes.byteLength !== 4 * layout.reduce((n, t) => n + t.length, 0)) fail();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = layout.map(t => Float64Array.from({ length: t.length }, (_, i) => finite(view.getFloat32(4 * (t.offset + i), true))));
  const manifest: ActionValueManifest = Object.freeze({ format: ACTION_VALUE_FORMAT, hidden, bottleneck,
    goalSchema: ACTION_VALUE_GOAL_SCHEMA, target: r.target, halfLifeMs: 60000, targetScale: 1,
    supportedOptions: Object.freeze(canonical), backbone, weightsSha256: sha });
  const result = Object.freeze({ sha256: sha, manifest }); tensors.set(result, Object.freeze(values)); return result;
}
export function readActionValues(weights: ActionValueWeights, input: LiveNetworkN2HiddenRead, inputGoal: ActionValueGoal): DecisionVector {
  const t = tensors.get(weights); if (t === undefined) fail();
  const r = record(input, ['atMs', 'weightsSha256', 'topHidden']); finite(r.atMs, 0);
  if (r.weightsSha256 !== weights.manifest.backbone.weightsSha256) fail();
  const goal = captureActionValueGoal(inputGoal);
  const x = [...array(r.topHidden, weights.manifest.hidden).map(v => finite(v)), ...goal.values];
  const [w1, b1, w2, b2] = t as readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  const mid = new Float64Array(weights.manifest.bottleneck);
  for (let i = 0; i < mid.length; i++) {
    let a = b1[i]!; for (let j = 0; j < x.length; j++) a += w1[i * x.length + j]! * x[j]!;
    mid[i] = Math.tanh(finite(a));
  }
  return Object.freeze(Object.fromEntries(DECISION_OPTIONS.map((option, k) => {
    if (!weights.manifest.supportedOptions.includes(option)) return [option, 0];
    let a = b2[k]!; for (let j = 0; j < mid.length; j++) a += w2[k * mid.length + j]! * mid[j]!;
    return [option, Math.tanh(finite(a))];
  })) as Record<DecisionOption, number>);
}
