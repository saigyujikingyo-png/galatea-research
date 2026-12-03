import { isProxy } from 'node:util/types';
import type { SourceRef } from './contracts.ts';
import { CoreError } from './validation.ts';

export const AFFECT_FEATURE_SCHEMA = 'affect-feature16-v1';
/** Preserve the offline feature/weight contract. Runtime interaction slots remain unknown until a native Core producer is bound. */
export const AFFECT_FEATURE_NAMES = Object.freeze([
  'body.fast', 'body.slow', 'interaction.engaged', 'interaction.declined',
  'memory.selectedCount', 'memory.valence', 'memory.valenceCoverage',
  'context.eventRate', 'context.novelty', 'context.demand', 'context.quiet',
  'reasoning.valence', 'reasoning.uncertainty', 'reasoning.load', 'cache.hitRate', 'cache.pressure',
] as const);
export const AFFECT_FEATURE_LIMITS = Object.freeze({ features: 16, sources: 32, consumed: 512,
  maxAgeMs: 3_600_000, defaultMaxAgeMs: 300_000, selfGeneratedGain: 0.1 });
export type AffectChannel = 'interaction' | 'memory' | 'context' | 'reasoning' | 'cache';
export type AffectOrigin = 'external' | 'self-generated';
export type AffectFeatureEvent = Readonly<{
  schema: typeof AFFECT_FEATURE_SCHEMA; channel: AffectChannel; origin: AffectOrigin; private: boolean;
  refs: readonly Readonly<SourceRef>[]; observedAtWallMs: number;
  values: readonly number[]; mask: readonly boolean[];
}>;
export const AFFECT_CHANNEL_SLOTS: Readonly<Record<AffectChannel, readonly number[]>> = Object.freeze({
  interaction: Object.freeze([2, 3]), memory: Object.freeze([4, 5, 6]),
  context: Object.freeze([7, 8, 9, 10]), reasoning: Object.freeze([11, 12, 13]), cache: Object.freeze([14, 15]),
});
export function affectInvalid(code = 'AFFECT_FEATURE_INVALID'): never { throw new CoreError(code); }

/** Pure descriptor capture. Do not inspect a caller value through property access or iteration. */
export function affectRecord(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) affectInvalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key))) affectInvalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    if (typeof key !== 'string' || (!required.includes(key) && !optional.includes(key))) affectInvalid();
    const d = descriptors[key]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) affectInvalid();
    copy[key] = d.value;
  }
  return copy;
}
export function affectArray(value: unknown, maximum: number, exact?: number): readonly unknown[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
    || Object.getPrototypeOf(value) !== Array.prototype) affectInvalid();
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length: unknown = descriptors.length?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum
    || (exact !== undefined && length !== exact) || Reflect.ownKeys(descriptors).length !== length + 1) affectInvalid();
  const copy: unknown[] = [];
  for (let i = 0; i < length; i++) {
    const d = descriptors[String(i)];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) affectInvalid();
    copy.push(d.value);
  }
  return Object.freeze(copy);
}
export function affectLabel(value: unknown): string {
  if (typeof value !== 'string' || value.trim() === '' || value.length > 128 || value.includes('\0')
    || Buffer.byteLength(value, 'utf8') > 512 || Buffer.from(value, 'utf8').toString('utf8') !== value) affectInvalid();
  return value;
}
export function affectTime(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) affectInvalid();
  return value;
}
export function copyAffectRefs(value: unknown): readonly Readonly<SourceRef>[] {
  const ids = new Set<string>();
  return Object.freeze(affectArray(value, AFFECT_FEATURE_LIMITS.sources).map(item => {
    const r = affectRecord(item, ['id', 'revision']), id = affectLabel(r.id), revision = affectTime(r.revision);
    if (revision < 1 || ids.has(id)) affectInvalid();
    ids.add(id); return Object.freeze({ id, revision });
  }));
}
export function copyAffectFeatureEvent(value: unknown): AffectFeatureEvent {
  const e = affectRecord(value, ['schema', 'channel', 'origin', 'private', 'refs', 'observedAtWallMs', 'values', 'mask']);
  if (e.schema !== AFFECT_FEATURE_SCHEMA || typeof e.channel !== 'string' || !Object.hasOwn(AFFECT_CHANNEL_SLOTS, e.channel)
    || (e.origin !== 'external' && e.origin !== 'self-generated') || typeof e.private !== 'boolean') affectInvalid();
  const channel = e.channel as AffectChannel;
  // These are engineering declarations, not an external outcome. They cannot switch origin by a string.
  if ((channel === 'reasoning' || channel === 'cache') !== (e.origin === 'self-generated')
    || (e.origin === 'self-generated' && e.private !== true)) affectInvalid();
  const refs = copyAffectRefs(e.refs);
  if (refs.length === 0) affectInvalid();
  const observedAtWallMs = affectTime(e.observedAtWallMs);
  const values = affectArray(e.values, 16, 16), mask = affectArray(e.mask, 16, 16);
  let count = 0;
  for (let i = 0; i < 16; i++) {
    const v = values[i], m = mask[i];
    if (typeof m !== 'boolean' || typeof v !== 'number' || !Number.isFinite(v)
      || v < (i === 5 || i === 11 ? -1 : 0) || v > 1 || (!m && v !== 0)
      || (m && !AFFECT_CHANNEL_SLOTS[channel].includes(i))) affectInvalid();
    if (m) count++;
  }
  if (count === 0) affectInvalid();
  return Object.freeze({ schema: AFFECT_FEATURE_SCHEMA, channel, origin: e.origin, private: e.private,
    refs, observedAtWallMs, values: values as readonly number[], mask: mask as readonly boolean[] });
}
export function affectNormalizedAge(ageMs: number): number {
  if (!Number.isFinite(ageMs) || ageMs < 0) affectInvalid();
  return Math.min(1, Math.log1p(ageMs) / Math.log1p(AFFECT_FEATURE_LIMITS.maxAgeMs));
}
