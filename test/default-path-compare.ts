// Default-path comparison helper. Test-only: it imports nothing from src/ and changes no production logic.
//
// A "capture" is what one scripted session produced, as plain JSON data in four streams:
//   model    - every request handed to the raw model port
//   edge     - every frame sent to the body (commands and link probes)
//   journal  - every row of the perceptual journal
//   receipts - the vault's request receipts (the other persistent side effect of a session)
//
// Two runs of the same code never agree byte for byte, because request ids, action ids and nonces are
// random. The helper therefore runs a session twice and maps ONLY what actually changed between the two
// runs, and only when the changed text is an id-shaped token (a UUID or a run of 16+ lowercase hex digits).
// Each such token is replaced by <id:N>, N being its order of first appearance. Everything else must be
// identical: no field is deleted or ignored, key order counts, and a difference that is not an id-shaped
// token is reported with its path instead of being mapped away.

export const DEFAULT_PATH_STREAMS = Object.freeze(['model', 'edge', 'journal', 'receipts'] as const);
export type DefaultPathStream = typeof DEFAULT_PATH_STREAMS[number];
export type DefaultPathCapture = Readonly<Record<DefaultPathStream, readonly unknown[]>>;
export type DefaultPathDifference = Readonly<{
  path: string; reason: 'TYPE' | 'LENGTH' | 'KEY' | 'VALUE' | 'TEXT' | 'UNSUPPORTED'; left: string; right: string;
}>;
export class DefaultPathError extends Error {
  readonly code: string;
  readonly difference: DefaultPathDifference | null;
  constructor(code: string, difference: DefaultPathDifference | null = null) {
    super(difference === null ? code : code + ' at ' + difference.path + ' (' + difference.reason + '): '
      + difference.left + ' <> ' + difference.right);
    this.name = 'DefaultPathError'; this.code = code; this.difference = difference;
  }
}

// The only shapes treated as possibly random. Extend deliberately, never to make a comparison pass.
const TOKEN = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{16,}/g;
const PLACEHOLDER = /<id:\d+>/;
const PREVIEW = 96;

type Plain = null | boolean | number | string | Plain[] | { [key: string]: Plain };
type Kind = 'null' | 'boolean' | 'number' | 'string' | 'array' | 'object' | 'unsupported';

function kindOf(value: unknown): Kind {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'array';
  switch (typeof value) {
    case 'boolean': return 'boolean';
    case 'number': return Number.isFinite(value) ? 'number' : 'unsupported';
    case 'string': return 'string';
    case 'object': {
      const prototype = Object.getPrototypeOf(value);
      return prototype === Object.prototype || prototype === null ? 'object' : 'unsupported';
    }
    default: return 'unsupported';
  }
}

function preview(value: unknown): string {
  let text: string;
  try { text = typeof value === 'string' ? JSON.stringify(value) : JSON.stringify(value) ?? String(value); }
  catch { text = String(value); }
  return text.length <= PREVIEW ? text : text.slice(0, PREVIEW) + '...(' + text.length + ' chars)';
}

/** Around the first differing character, so a long prompt or journal payload stays readable. */
function textWindows(left: string, right: string): Readonly<{ left: string; right: string }> {
  let at = 0;
  while (at < left.length && at < right.length && left[at] === right[at]) at++;
  const from = Math.max(0, at - 32), cut = (text: string) => JSON.stringify(text.slice(from, at + 48));
  return { left: '@' + at + ' ' + cut(left), right: '@' + at + ' ' + cut(right) };
}

/** Deep copy into plain JSON data. Properties whose value is undefined are absent, exactly as they are on
 * the wire; anything else that JSON cannot carry is an error instead of being dropped silently. */
export function toPlain(value: unknown, path = ''): unknown {
  if (value instanceof Uint8Array) return { $hex: Buffer.from(value).toString('hex') };
  const kind = kindOf(value);
  if (kind === 'array') return (value as unknown[]).map((item, index) => toPlain(item, path + '/' + index));
  if (kind === 'object') {
    const copy: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      if (item !== undefined) copy[key] = toPlain(item, path + '/' + key);
    }
    return copy;
  }
  if (kind === 'unsupported') {
    throw new DefaultPathError('CAPTURE_NOT_PLAIN_DATA',
      { path: path === '' ? '/' : path, reason: 'UNSUPPORTED', left: preview(value), right: '' });
  }
  return value;
}

type StringCheck = (left: string, right: string, path: string) => DefaultPathDifference | null;

function walk(left: unknown, right: unknown, path: string, strings: StringCheck): DefaultPathDifference | null {
  const kind = kindOf(left), other = kindOf(right), at = path === '' ? '/' : path;
  if (kind === 'unsupported' || other === 'unsupported') {
    return { path: at, reason: 'UNSUPPORTED', left: preview(left), right: preview(right) };
  }
  if (kind !== other) return { path: at, reason: 'TYPE', left: preview(left), right: preview(right) };
  if (kind === 'string') return strings(left as string, right as string, at);
  if (kind === 'array') {
    const a = left as unknown[], b = right as unknown[];
    for (let index = 0; index < Math.min(a.length, b.length); index++) {
      const difference = walk(a[index], b[index], path + '/' + index, strings);
      if (difference !== null) return difference;
    }
    return a.length === b.length ? null
      : { path: at, reason: 'LENGTH', left: a.length + ' items', right: b.length + ' items' };
  }
  if (kind === 'object') {
    // Ordered entries: a reordered, added or deleted field is a difference. Keys may themselves carry ids.
    const a = Object.entries(left as Record<string, unknown>), b = Object.entries(right as Record<string, unknown>);
    for (let index = 0; index < Math.min(a.length, b.length); index++) {
      const [key, value] = a[index]!, [otherKey, otherValue] = b[index]!;
      const keyDifference = strings(key, otherKey, path + '/#key' + index);
      if (keyDifference !== null) return { ...keyDifference, reason: 'KEY' };
      const difference = walk(value, otherValue, path + '/' + key, strings);
      if (difference !== null) return difference;
    }
    return a.length === b.length ? null : { path: at, reason: 'KEY',
      left: preview(a.slice(b.length).map(entry => entry[0])), right: preview(b.slice(a.length).map(entry => entry[0])) };
  }
  return left === right ? null : { path: at, reason: 'VALUE', left: preview(left), right: preview(right) };
}

const exactStrings: StringCheck = (left, right, path) => left === right ? null
  : { path, reason: 'TEXT', ...textWindows(left, right) };

/** First place where two plain values differ, or null. Exact: nothing is mapped. */
export function firstDifference(left: unknown, right: unknown): DefaultPathDifference | null {
  return walk(left, right, '', exactStrings);
}

function split(text: string): Readonly<{ literals: string[]; tokens: string[] }> {
  const literals: string[] = [], tokens: string[] = [];
  let from = 0;
  for (const match of text.matchAll(TOKEN)) {
    literals.push(text.slice(from, match.index)); tokens.push(match[0]); from = match.index + match[0].length;
  }
  literals.push(text.slice(from));
  return { literals, tokens };
}

export type VolatileTokens = Readonly<{ left: ReadonlySet<string>; right: ReadonlySet<string> }>;

/** Compares two runs. Returns the first difference that is NOT confined to id-shaped tokens (or null), and
 * collects, per run, the tokens that differed. A token that is identical in both runs is never collected:
 * a content digest that is the same on both sides stays verbatim and is compared exactly later. */
export function findUnmappedDifference(left: DefaultPathCapture, right: DefaultPathCapture,
  volatile: { left: Set<string>; right: Set<string> } = { left: new Set(), right: new Set() }): DefaultPathDifference | null {
  const strings: StringCheck = (a, b, path) => {
    if (a === b) return null;
    const x = split(a), y = split(b);
    if (x.tokens.length !== y.tokens.length || x.literals.some((literal, index) => literal !== y.literals[index])) {
      return { path, reason: 'TEXT', ...textWindows(a, b) };
    }
    x.tokens.forEach((token, index) => {
      const other = y.tokens[index]!;
      if (token !== other) { volatile.left.add(token); volatile.right.add(other); }
    });
    return null;
  };
  for (const stream of DEFAULT_PATH_STREAMS) {
    const difference = walk(left[stream], right[stream], '/' + stream, strings);
    if (difference !== null) return difference;
  }
  return null;
}

/** Replaces every occurrence of a volatile token by <id:N>, numbered by first appearance while reading the
 * streams in their fixed order. Tokens that were not volatile are left exactly as they are. */
export function normalizeCapture(capture: DefaultPathCapture, volatile: ReadonlySet<string>): DefaultPathCapture {
  const numbers = new Map<string, number>();
  const text = (value: string): string => {
    if (PLACEHOLDER.test(value)) throw new DefaultPathError('CAPTURE_ALREADY_CONTAINS_PLACEHOLDER');
    return value.replace(TOKEN, token => {
      if (!volatile.has(token)) return token;
      let number = numbers.get(token);
      if (number === undefined) { number = numbers.size + 1; numbers.set(token, number); }
      return '<id:' + number + '>';
    });
  };
  const copy = (value: unknown): Plain => {
    const kind = kindOf(value);
    if (kind === 'string') return text(value as string);
    if (kind === 'array') return (value as unknown[]).map(copy);
    if (kind === 'object') {
      const result: { [key: string]: Plain } = {};
      for (const [key, item] of Object.entries(value as Record<string, unknown>)) result[text(key)] = copy(item);
      return result;
    }
    if (kind === 'unsupported') throw new DefaultPathError('CAPTURE_NOT_PLAIN_DATA');
    return value as Plain;
  };
  const result = {} as Record<DefaultPathStream, readonly unknown[]>;
  for (const stream of DEFAULT_PATH_STREAMS) result[stream] = capture[stream].map(copy);
  return Object.freeze(result);
}

/** Two runs of the same session must agree once the ids that really changed are numbered consistently.
 * Returns the normalized capture (identical for both runs) and how many distinct ids were mapped. */
export function reconcileRuns(first: DefaultPathCapture, second: DefaultPathCapture):
  Readonly<{ capture: DefaultPathCapture; mapped: number }> {
  const volatile = { left: new Set<string>(), right: new Set<string>() };
  const unmapped = findUnmappedDifference(first, second, volatile);
  if (unmapped !== null) throw new DefaultPathError('RUNS_DIFFER_OUTSIDE_IDS', unmapped);
  const left = normalizeCapture(first, volatile.left), right = normalizeCapture(second, volatile.right);
  // Catches an id used consistently in one run but not in the other (for example reused twice vs. two ids).
  const disagreement = firstDifference(left, right);
  if (disagreement !== null) throw new DefaultPathError('RUNS_DISAGREE_AFTER_MAPPING', disagreement);
  return Object.freeze({ capture: left, mapped: volatile.left.size });
}

/** A capture holding one stream only, for per-stream assertions. */
export function onlyStream(capture: DefaultPathCapture, stream: DefaultPathStream): DefaultPathCapture {
  const result = {} as Record<DefaultPathStream, readonly unknown[]>;
  for (const name of DEFAULT_PATH_STREAMS) result[name] = name === stream ? capture[name] : [];
  return Object.freeze(result);
}
