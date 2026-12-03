import { createHash } from 'node:crypto';
import { types } from 'node:util';

export const SLEEP_Q = 1_000_000;
export const SLEEP_CHANNELS = ['fatigue', 'load', 'arousal', 'uncertainty', 'valence', 'novelty'] as const;
export type SleepChannel = typeof SLEEP_CHANNELS[number];
export const SLEEP_STATE_KERNEL = Object.freeze({
  schema: 'sleep-state-kernel/v1', q: SLEEP_Q, binMs: 60_000, maxHoldMs: 120_000,
  maxHistoryMs: 7 * 86_400_000, maxWarmupMs: 6 * 86_400_000,
  initialWeight: (1n << 96n).toString(), fastN: 255, fastD: 256, slowN: 4095, slowD: 4096,
  fastCoverageQ: 800_000, slowCoverageQ: 500_000, latestMaxAgeMs: 120_000,
  rounding: 'NEAREST_TIES_TO_EVEN', sqrt: 'FLOOR', binAnchor: 'UTC_EPOCH',
} as const);
export type SleepStatePolicy = Readonly<{ windowStartMs: number; asOfMs: number; warmupMs: number }>;
export type SleepDependency = 'SYNTHETIC_CLOCK' | 'SYNTHETIC_NONINTERACTIVE_DRIVER';
export type SleepStateTrace = Readonly<{
  schema: 'sleep-state-trace/v1'; provenance: 'SYNTHETIC_NONINTERACTIVE';
  dependencies: readonly SleepDependency[];
  samples: readonly Readonly<{ channel: SleepChannel; timestampMs: number; valueQ: number }>[];
}>;
export type SleepComponent = Readonly<{
  valueQ: number | null; mask: boolean; reason: string | null;
}>;
export type SleepMoment = Readonly<{
  mask: boolean; reason: string | null; meanQ: number | null; varQ2: number | null; volQ: number | null;
  coverageQ: number; latestAgeMs: number | null; validDurationMs: number;
  W: string; S: string; S2: string; possibleW: string;
}>;
export type SleepStateBin = Readonly<{
  startMs: number; endMs: number; durationMs: number; integralQMs: string; integralQ2Ms: string;
}>;
export type SleepChannelState = Readonly<{
  bins: readonly SleepStateBin[]; fast: SleepMoment; slow: SleepMoment; previousHourFast: SleepMoment;
  delta: SleepComponent; fastVol: SleepComponent; slopePerHour: SleepComponent;
  mask: boolean; reason: string | null; missing: readonly string[]; latestAgeMs: number | null;
}>;
export type FrozenSleepState = Readonly<{
  schema: 'sleep-state/v1'; assurance: 'SYNTHETIC_ONLY'; crossMachineRecomputation: 'NOT_RUN';
  policy: SleepStatePolicy; configDigest: string; trace: SleepStateTrace; traceDigest: string;
  channels: Readonly<Record<SleepChannel, SleepChannelState>>; stateDigest: string;
}>;

export function sleepFail(code: string): never { throw new Error('SLEEP_STATE_' + code); }
export function sleepInteger(n: number, min = 0, max = Number.MAX_SAFE_INTEGER): void {
  if (!Number.isSafeInteger(n) || Object.is(n, -0) || n < min || n > max) sleepFail('INTEGER');
}
export function sleepKeys(value: object, keys: readonly string[]): void {
  if (!value || typeof value !== 'object' || Array.isArray(value) ||
      Object.keys(value).length !== keys.length || Object.keys(value).some(k => !keys.includes(k))) sleepFail('FIELDS');
}
export function sleepDigestText(value: string): void {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/u.test(value)) sleepFail('DIGEST');
}
export function sleepText(value: string, max = 256): void {
  if (typeof value !== 'string' || !value.length || value.length > max || value.includes('\0') ||
      /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) sleepFail('TEXT');
}
export const sleepCompare = (a: string, b: string): number => Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'));
/** Snapshot data descriptors, never getters, proxies or toJSON. Floats are allowed ONLY
 * at the legacy logprob receipt boundary, before explicit fixed-point quantization. */
export function sleepDataCopy<T>(raw: T, finiteNumbers = false): T {
  let nodes = 0;
  const visit = (v: unknown, depth: number): unknown => {
    if (++nodes > 3_000_000 || depth > 40) sleepFail('LIMIT');
    if (v === null || typeof v === 'boolean') return v;
    if (typeof v === 'number') {
      if (!Number.isFinite(v) || Object.is(v, -0) || (!finiteNumbers && !Number.isSafeInteger(v))) sleepFail('INTEGER');
      return v;
    }
    if (typeof v === 'string') {
      if (v.length > 2 * 1024 * 1024 || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(v)) sleepFail('TEXT');
      return v;
    }
    if (typeof v !== 'object' || types.isProxy(v)) sleepFail('DATA_ONLY');
    const array = Array.isArray(v);
    if (!array && ![Object.prototype, null].includes(Object.getPrototypeOf(v))) sleepFail('DATA_ONLY');
    const ds = Object.getOwnPropertyDescriptors(v), names = Reflect.ownKeys(ds);
    if (array) {
      const length = ds.length!.value as number; sleepInteger(length, 0, 131_072);
      if (names.length !== length + 1) sleepFail('DATA_ONLY');
      return Array.from({ length }, (_, i) => {
        const d = ds[String(i)];
        if (!d || !('value' in d) || !d.enumerable) sleepFail('DATA_ONLY');
        return visit(d.value, depth + 1);
      });
    }
    const out: Record<string, unknown> = Object.create(null);
    for (const name of names) {
      if (typeof name !== 'string') sleepFail('DATA_ONLY');
      const d = ds[name]!;
      if (!('value' in d) || !d.enumerable) sleepFail('DATA_ONLY');
      out[name] = visit(d.value, depth + 1);
    }
    return out;
  };
  return visit(raw, 0) as T;
}
export function sleepFreeze<T>(v: T): T {
  if (v !== null && typeof v === 'object') {
    for (const x of Object.values(v)) sleepFreeze(x);
    Object.freeze(v);
  }
  return v;
}
/** Integers only, UTF-8 byte ordering, no locale, no whitespace and no -0. */
export function sleepCanonical(raw: unknown): string {
  const encode = (v: unknown): string => {
    if (Array.isArray(v)) return '[' + v.map(encode).join(',') + ']';
    if (v !== null && typeof v === 'object') {
      const r = v as Record<string, unknown>;
      return '{' + Object.keys(r).sort(sleepCompare).map(k => JSON.stringify(k) + ':' + encode(r[k])).join(',') + '}';
    }
    return JSON.stringify(v);
  };
  return encode(sleepDataCopy(raw));
}
export const sleepHash = (value: unknown): string => createHash('sha256').update(sleepCanonical(value), 'utf8').digest('hex');
export const sleepBytesHash = (bytes: string): string => createHash('sha256').update(bytes, 'utf8').digest('hex');
export function sleepRoundEven(n: bigint, d: bigint): bigint {
  if (d <= 0n) sleepFail('DIVISOR');
  const sign = n < 0n ? -1n : 1n, a = n < 0n ? -n : n;
  const quotient = a / d, remainder = a % d;
  return sign * (quotient + (2n * remainder > d || (2n * remainder === d && quotient % 2n === 1n) ? 1n : 0n));
}
export function sleepSqrt(n: bigint): bigint {
  if (n < 0n) sleepFail('SQRT');
  if (n < 2n) return n;
  let x = 1n << BigInt(Math.ceil(n.toString(2).length / 2));
  for (;;) { const y = (x + n / x) / 2n; if (y >= x) return x; x = y; }
}
export const sleepClampQ = (x: number): number => Math.max(-SLEEP_Q, Math.min(SLEEP_Q, x));
export function sleepDependencies(raw: readonly SleepDependency[]): void {
  if (!Array.isArray(raw) || raw.length < 1 || raw.length > 2 ||
      raw.some(x => x !== 'SYNTHETIC_CLOCK' && x !== 'SYNTHETIC_NONINTERACTIVE_DRIVER') ||
      new Set(raw).size !== raw.length) sleepFail('INTERACTION_OR_UNKNOWN_DEPENDENCY');
}

type Span = { start: number; end: number; value: number };
const component = (valueQ: number | null, reason: string | null): SleepComponent => ({ valueQ, mask: reason === null, reason });
function weights(n: number, d: number, count: number): bigint[] {
  const out = [1n << 96n];
  for (let i = 1; i <= count; i++) out.push(sleepRoundEven(out[i - 1]! * BigInt(n), BigInt(d)));
  return out;
}
function makeBins(spans: readonly Span[], start: number, end: number): SleepStateBin[] {
  const bins: SleepStateBin[] = [];
  if (end <= start) return bins;
  let cursor = 0;
  for (let edge = Math.floor(start / 60_000) * 60_000; edge < end; edge += 60_000) {
    const lo = Math.max(start, edge), hi = Math.min(end, edge + 60_000);
    while (cursor < spans.length && spans[cursor]!.end <= lo) cursor++;
    let duration = 0, integral = 0n, squared = 0n;
    for (let j = cursor; j < spans.length && spans[j]!.start < hi; j++) {
      const s = spans[j]!, dt = Math.max(0, Math.min(s.end, hi) - Math.max(s.start, lo));
      duration += dt; integral += BigInt(s.value) * BigInt(dt); squared += BigInt(s.value) ** 2n * BigInt(dt);
    }
    bins.push({ startMs: lo, endMs: hi, durationMs: duration, integralQMs: integral.toString(), integralQ2Ms: squared.toString() });
  }
  return bins;
}
function moment(bins: readonly SleepStateBin[], end: number, latest: number | null, w: readonly bigint[], threshold: number): SleepMoment {
  let W = 0n, S = 0n, S2 = 0n, possible = 0n, duration = 0;
  const edge = Math.floor((end - 1) / 60_000);
  for (const b of bins) {
    const age = edge - Math.floor(b.startMs / 60_000), weight = w[age]!;
    W += weight * BigInt(b.durationMs); S += weight * BigInt(b.integralQMs);
    S2 += weight * BigInt(b.integralQ2Ms);
    duration += b.durationMs;
  }
  // Full seven-day support, including missing prehistory; never shorten the
  // denominator to the declared input window or first/last available sample.
  const fullStart = end - SLEEP_STATE_KERNEL.maxHistoryMs;
  for (let grid = Math.floor(fullStart / 60_000) * 60_000; grid < end; grid += 60_000) {
    const dt = Math.min(end, grid + 60_000) - Math.max(fullStart, grid);
    possible += w[edge - Math.floor(grid / 60_000)]! * BigInt(dt);
  }
  const coverageQ = possible ? Number(sleepRoundEven(W * BigInt(SLEEP_Q), possible)) : 0;
  const age = latest === null ? null : end - latest;
  // Gate using exact integers, not the rounded display coverage.
  const reason = bins.length === 0 ? 'COLD_START' : W === 0n ? 'NO_OBSERVATION'
    : age === null || age > 120_000 ? 'STALE' : W * BigInt(SLEEP_Q) < possible * BigInt(threshold) ? 'LOW_COVERAGE' : null;
  const mean = W ? sleepRoundEven(S, W) : 0n;
  // Round the central moment only once; rounding mean before squaring breaks
  // translation invariance near large offsets and small true variances.
  const variance = W ? sleepRoundEven(S2 * W - S * S, W * W) : 0n;
  const varQ2 = variance < 0n ? 0n : variance;
  return { mask: reason === null, reason, meanQ: reason ? null : Number(mean), varQ2: reason ? null : Number(varQ2),
    volQ: reason ? null : Number(sleepSqrt(varQ2)), coverageQ, latestAgeMs: age, validDurationMs: duration,
    W: W.toString(), S: S.toString(), S2: S2.toString(), possibleW: possible.toString() };
}

/** Explicit synthetic, noninteractive measurements only; no Affect/runtime imports.
 * All intervals are half-open. A sample holds until min(next timestamp, t+120s).
 * Minute ages use the UTC grid containing end-1ms. Missing duration stays missing. */
export function freezeSleepState(rawTrace: SleepStateTrace, rawPolicy: SleepStatePolicy): FrozenSleepState {
  const trace = sleepDataCopy(rawTrace), policy = sleepDataCopy(rawPolicy);
  sleepKeys(policy, ['windowStartMs', 'asOfMs', 'warmupMs']);
  sleepInteger(policy.windowStartMs); sleepInteger(policy.asOfMs, policy.windowStartMs + 1);
  sleepInteger(policy.warmupMs, 0, SLEEP_STATE_KERNEL.maxWarmupMs);
  const start = policy.windowStartMs - policy.warmupMs;
  if (start < 0 || policy.asOfMs - start > SLEEP_STATE_KERNEL.maxHistoryMs) sleepFail('HISTORY_WINDOW');
  sleepKeys(trace, ['schema', 'provenance', 'dependencies', 'samples']);
  if (trace.schema !== 'sleep-state-trace/v1' || trace.provenance !== 'SYNTHETIC_NONINTERACTIVE') sleepFail('INTERACTION_OR_PROVENANCE');
  sleepDependencies(trace.dependencies);
  if (!Array.isArray(trace.samples) || trace.samples.length > 131_072) sleepFail('LIMIT');
  const unique = new Map<string, SleepStateTrace['samples'][number]>();
  for (const s of trace.samples) {
    sleepKeys(s, ['channel', 'timestampMs', 'valueQ']);
    if (!(SLEEP_CHANNELS as readonly string[]).includes(s.channel)) sleepFail('INTERACTION_OR_CHANNEL');
    sleepInteger(s.timestampMs, Math.max(0, start - 120_000), policy.asOfMs);
    sleepInteger(s.valueQ, -SLEEP_Q, SLEEP_Q);
    const key = s.channel + ':' + s.timestampMs, previous = unique.get(key);
    if (previous && previous.valueQ !== s.valueQ) sleepFail('TIMESTAMP_CONFLICT');
    unique.set(key, s);
  }
  const normalized: SleepStateTrace = { ...trace, dependencies: [...trace.dependencies].sort(sleepCompare),
    samples: [...unique.values()].sort((a, b) => sleepCompare(a.channel, b.channel) || a.timestampMs - b.timestampMs) };
  const count = Math.ceil(SLEEP_STATE_KERNEL.maxHistoryMs / 60_000) + 1;
  const fastWeights = weights(255, 256, count), slowWeights = weights(4095, 4096, count);
  const channels = {} as Record<SleepChannel, SleepChannelState>;
  for (const name of SLEEP_CHANNELS) {
    const samples = normalized.samples.filter(s => s.channel === name), spans: Span[] = [];
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i]!, end = Math.min(s.timestampMs + 120_000, samples[i + 1]?.timestampMs ?? policy.asOfMs, policy.asOfMs);
      if (end > s.timestampMs) spans.push({ start: s.timestampMs, end, value: s.valueQ });
    }
    const bins = makeBins(spans, start, policy.asOfMs);
    const latest = samples.at(-1)?.timestampMs ?? null;
    const fast = moment(bins, policy.asOfMs, latest, fastWeights, 800_000);
    const slow = moment(bins, policy.asOfMs, latest, slowWeights, 500_000);
    const priorEnd = policy.asOfMs - 3_600_000;
    const priorBins = makeBins(spans, start, priorEnd);
    const priorLatest = samples.filter(s => s.timestampMs <= priorEnd).at(-1)?.timestampMs ?? null;
    const previousHourFast = moment(priorBins, priorEnd, priorLatest, fastWeights, 800_000);
    const delta = fast.mask && slow.mask ? component(Number(sleepRoundEven(BigInt(fast.meanQ! - slow.meanQ!), 2n)), null)
      : component(null, 'FAST_OR_SLOW_MISSING');
    const fastVol = fast.mask ? component(fast.volQ, null) : component(null, fast.reason);
    const slopePerHour = fast.mask && previousHourFast.mask ? component(sleepClampQ(fast.meanQ! - previousHourFast.meanQ!), null)
      : component(null, 'CURRENT_OR_PREVIOUS_HOUR_MISSING');
    const missing = [!fast.mask ? 'fast:' + fast.reason : null, !slow.mask ? 'slow:' + slow.reason : null,
      !delta.mask ? 'delta:' + delta.reason : null, !fastVol.mask ? 'vol:' + fastVol.reason : null,
      !slopePerHour.mask ? 'slope:' + slopePerHour.reason : null].filter((x): x is string => x !== null);
    channels[name] = { bins, fast, slow, previousHourFast, delta, fastVol, slopePerHour,
      mask: missing.length === 0, reason: missing.length ? 'DEGRADED' : null, missing, latestAgeMs: fast.latestAgeMs };
  }
  const body = { schema: 'sleep-state/v1' as const, assurance: 'SYNTHETIC_ONLY' as const, crossMachineRecomputation: 'NOT_RUN' as const,
    policy, configDigest: sleepHash([SLEEP_STATE_KERNEL, policy]), trace: normalized,
    traceDigest: sleepHash(normalized), channels };
  return sleepFreeze({ ...body, stateDigest: sleepHash(body) });
}

/** Recompute declarations; neither hashes nor this function confer authority. */
export function verifyFrozenSleepState(raw: FrozenSleepState): FrozenSleepState {
  const state = sleepDataCopy(raw), expected = freezeSleepState(state.trace, state.policy);
  if (sleepCanonical(state) !== sleepCanonical(expected)) sleepFail('STATE_BINDING');
  return expected;
}
