/** Closed-record helpers in Core's style (validation.ts / inbox-cue-ingress.ts): no accessors, proxies,
 * inherited fields, symbols or extra keys survive a boundary decode. Every failure is a stable code. */
import { isProxy } from 'node:util/types';

export class SensoryError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'SensoryError'; this.code = code; }
}
export function fail(code: string): never { throw new SensoryError(code); }
export function errorCode(error: unknown): string {
  return error instanceof SensoryError ? error.code : 'INTERNAL';
}

/** Own enumerable data properties only; `required` must all be present, `optional` may be absent. */
export function closedRecord(value: unknown, required: readonly string[], optional: readonly string[] = [],
  code = 'SHAPE'): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value) || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value) as object | null)) fail(code);
  const descriptors = Object.getOwnPropertyDescriptors(value);
  const names = Reflect.ownKeys(descriptors);
  const copy: Record<string, unknown> = Object.create(null);
  for (const name of names) {
    if (typeof name !== 'string' || (!required.includes(name) && !optional.includes(name))) fail(code);
    const d = descriptors[name]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) fail(code);
    copy[name] = d.value;
  }
  for (const key of required) if (!Object.hasOwn(copy, key)) fail(code);
  return copy;
}

export function closedArray<T>(value: unknown, maximum: number, read: (item: unknown) => T, code = 'SHAPE'): readonly T[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype) fail(code);
  const descriptors = Object.getOwnPropertyDescriptors(value);
  const length: unknown = Object.getOwnPropertyDescriptor(value, 'length')?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum
    || Reflect.ownKeys(descriptors).length !== length + 1) fail(code);
  const result: T[] = [];
  for (let i = 0; i < length; i++) {
    const d = descriptors[String(i)];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail(code);
    result.push(read(d.value));
  }
  return Object.freeze(result);
}

const CONTROL = /[\u0000-\u001f\u007f-\u009f]/u;
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
/** No lone surrogates (ES2024 isWellFormed, kept to the ES2023 lib like Core's live-choice-wire.ts). */
export function wellFormed(value: string): boolean { return !LONE_SURROGATE.test(value); }
/** Nonblank, well-formed Unicode, no NUL, bounded in both UTF-16 units and UTF-8 bytes. Newlines allowed. */
export function text(value: unknown, maxBytes: number, code = 'TEXT'): string {
  if (typeof value !== 'string' || value.trim() === '' || value.includes('\0') || !wellFormed(value)
    || value.length > maxBytes || Buffer.byteLength(value, 'utf8') > maxBytes) fail(code);
  return value;
}
/** Invisible or reordering characters: zero-width and joiners, bidi controls, line/paragraph separators, soft hyphen,
 * fillers, variation selectors and tag characters (which can hide ASCII text). Written as numbers, not literals. */
const INVISIBLE_RANGES: readonly (readonly [number, number])[] = [[0x00ad, 0x00ad], [0x034f, 0x034f], [0x061c, 0x061c],
  [0x115f, 0x1160], [0x180e, 0x180e], [0x200b, 0x200f], [0x2028, 0x202e], [0x2060, 0x206f], [0x3164, 0x3164], [0xfe00, 0xfe0f],
  [0xfeff, 0xfeff], [0xffa0, 0xffa0], [0xe0000, 0xe007f], [0xe0100, 0xe01ef]];
export function hasInvisible(value: string): boolean {
  for (const ch of value) { const c = ch.codePointAt(0)!; if (INVISIBLE_RANGES.some(([a, b]) => c >= a && c <= b)) return true; }
  return false;
}
/** Short control-free label or opaque reference. */
export function label(value: unknown, maxBytes = 128, code = 'LABEL'): string {
  const result = text(value, maxBytes, code);
  if (CONTROL.test(result) || hasInvisible(result) || result.trim() !== result) fail(code);
  return result;
}
export function nullableLabel(value: unknown, maxBytes = 128, code = 'LABEL'): string | null {
  return value === null ? null : label(value, maxBytes, code);
}
export function finite(value: unknown, minimum: number, maximum: number, code = 'NUMBER'): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) fail(code);
  return value === 0 ? 0 : value;
}
export function integer(value: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER, code = 'INTEGER'): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum || value > maximum) fail(code);
  return value;
}
export function probability(value: unknown, code = 'CONFIDENCE'): number { return finite(value, 0, 1, code); }
export function bool(value: unknown, code = 'BOOLEAN'): boolean {
  if (typeof value !== 'boolean') fail(code);
  return value;
}
export function oneOf<T extends string>(value: unknown, allowed: readonly T[], code = 'ENUM'): T {
  if (typeof value !== 'string' || !allowed.includes(value as T)) fail(code);
  return value as T;
}
/** Text positions are Unicode code points, never UTF-16 units or bytes (a cursor must not split a character). */
export function codePoints(value: string): number { return [...value].length; }
export function sliceCodePoints(value: string, from: number, to?: number): string {
  return [...value].slice(from, to).join('');
}
const GRAPHEMES = new Intl.Segmenter('und', { granularity: 'grapheme' });
/** The largest grapheme boundary at or before a code-point cursor. A cut never ends inside a cluster
 * (ZWJ emoji, combining marks, flags): a half-played cluster counts as unsaid. */
export function graphemeFloor(value: string, cursor: number): number {
  let boundary = 0, offset = 0;
  for (const { segment } of GRAPHEMES.segment(value)) {
    const next = offset + codePoints(segment);
    if (next > cursor) break;
    boundary = offset = next;
  }
  return boundary;
}
export function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const key of Reflect.ownKeys(value)) deepFreeze((value as Record<PropertyKey, unknown>)[key]);
    Object.freeze(value);
  }
  return value;
}
