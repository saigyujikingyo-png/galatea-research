import { isProxy } from 'node:util/types';

/** Numeric predictions only. This module performs no I/O and authenticates no producer. */
const semantics = 'NUMERIC_ESTIMATE_NOT_PLAYBACK' as const;
const realProducer = 'MISSING' as const;
const version = 'speech-forward/v1' as const;
export const SPEECH_FORWARD_FEATURES = Object.freeze([
  '1', 'units/rate', 'pauseCount*pauseScale', 'units', 'contention', 'queueAheadMs',
  '(units/rate)*contention', 'zh', 'ja', 'en',
] as const);
const units = Object.freeze({ time: 'ms', physicalRate: 'relative-physical-speed', unitCount: 'speech-unit' } as const);
const targets = ['durationMs', 'readyDelayMs', 'arrivalDelayMs'] as const;
const dimension = 10, maximumRows = 4096, maximumTimeMs = 86_400_000;
type Target = typeof targets[number];
export type SpeechForwardTargets = Readonly<Record<Target, number>>;
export type SpeechForwardInputs = Readonly<{
  /** physicalRate is a relative physical speed, never a backend/SAPI integer level. */
  sampleId: string; unitCount: number; physicalRate: number; pauseCount: number; pauseScale: number;
  language: 'zh' | 'ja' | 'en'; contention: number; queueAheadMs: number;
}>;
/** Caller-declared complete PCM extent. Exact duration does not establish capture, playback or hearing. */
export type SpeechForwardPcm = Readonly<{ frames: number; sampleRate: number }>;
export type SpeechForwardLabel = Readonly<{ kind: 'complete'; sampleId: string; targets: SpeechForwardTargets }>
  | Readonly<{ kind: 'censored'; sampleId: string; observedUntilMs: number; reason: string }>
  | Readonly<{ kind: 'missing'; sampleId: string; reason: string }>;
export type SpeechForwardRow = Readonly<{
  inputs: SpeechForwardInputs; label: SpeechForwardLabel; pcm?: SpeechForwardPcm;
}>;
export type SpeechForwardModel = Readonly<{
  version: typeof version; semantics: typeof semantics; realProducer: typeof realProducer;
  featureOrder: typeof SPEECH_FORWARD_FEATURES; units: typeof units; lambda: number;
  means: readonly number[]; scales: readonly number[]; weights: Readonly<Record<Target, readonly number[]>>;
}>;
export type SpeechForwardUnknown = Readonly<{ kind: 'UNKNOWN'; semantics: typeof semantics;
  realProducer: typeof realProducer; reason: string }>;
export type SpeechForwardEstimate = Readonly<{
  kind: 'estimate'; semantics: typeof semantics; realProducer: typeof realProducer;
  inputs: SpeechForwardInputs; pcm: SpeechForwardPcm | null; durationBasis: 'regression' | 'pcm';
  raw: SpeechForwardTargets; values: SpeechForwardTargets; constrained: readonly Target[];
}>;
function unknown(reason: string): SpeechForwardUnknown {
  return Object.freeze({ kind: 'UNKNOWN', semantics, realProducer, reason });
}
function invalid(detail: string): never { throw new Error(`INVALID_SPEECH_FORWARD_${detail}`); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid('OBJECT');
  const keys = Reflect.ownKeys(value);
  if (keys.some(key => typeof key !== 'string' || ![...required, ...optional].includes(key))
    || required.some(key => !Object.hasOwn(value, key))) invalid('KEYS');
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys as string[]) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key)!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid('PROPERTY');
    copy[key] = descriptor.value as unknown;
  }
  return copy;
}
function list(value: unknown, limit: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype
    || value.length > limit || Reflect.ownKeys(value).length !== value.length + 1) invalid('ARRAY');
  const copy: unknown[] = [];
  for (let index = 0; index < value.length; index++) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(index));
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid('ARRAY');
    copy.push(descriptor.value as unknown);
  }
  return copy;
}
function number(value: unknown, low = -Number.MAX_VALUE, high = Number.MAX_VALUE, integer = false): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < low || value > high
    || (integer && !Number.isSafeInteger(value))) invalid('NUMBER');
  return value === 0 ? 0 : value;
}
function text(value: unknown): string {
  if (typeof value !== 'string' || value.length < 1 || value.length > 128 || /[\u0000-\u001f]/u.test(value)) invalid('TEXT');
  return value;
}
const inputKeys = ['sampleId', 'unitCount', 'physicalRate', 'pauseCount', 'pauseScale', 'language', 'contention', 'queueAheadMs'] as const;
function copyInputs(value: unknown): SpeechForwardInputs | null {
  if (value === null || value === undefined) return null;
  const input = record(value, [], inputKeys);
  // A missing feature never means zero. Invalid supplied values are rejected even alongside missing ones.
  const sampleId = input.sampleId == null ? null : text(input.sampleId);
  const numeric = (key: string, low: number, high: number, integer = false) =>
    input[key] == null ? null : number(input[key], low, high, integer);
  const unitCount = numeric('unitCount', 0, 4096, true), physicalRate = numeric('physicalRate', 0.1, 10);
  const pauseCount = numeric('pauseCount', 0, 4096, true), pauseScale = numeric('pauseScale', 0, 10);
  const contention = numeric('contention', 0, 1), queueAheadMs = numeric('queueAheadMs', 0, 3_600_000);
  const language = input.language;
  if (language != null && language !== 'zh' && language !== 'ja' && language !== 'en') invalid('LANGUAGE');
  if (sampleId === null || unitCount === null || physicalRate === null || pauseCount === null
    || pauseScale === null || contention === null || queueAheadMs === null || language == null) return null;
  return Object.freeze({ sampleId, unitCount, physicalRate, pauseCount, pauseScale, language, contention, queueAheadMs });
}
function copyPcm(value: unknown): SpeechForwardPcm | null {
  if (value === undefined) return null;
  const pcm = record(value, ['frames', 'sampleRate']);
  const frames = number(pcm.frames, 0, 4_294_967_295, true), sampleRate = number(pcm.sampleRate, 1, 384_000, true);
  if (1000 * frames / sampleRate > maximumTimeMs) invalid('PCM_DURATION');
  return Object.freeze({ frames, sampleRate });
}
function copyTargets(value: unknown): SpeechForwardTargets {
  const source = record(value, targets);
  const durationMs = number(source.durationMs, 0, maximumTimeMs);
  const readyDelayMs = number(source.readyDelayMs, 0, maximumTimeMs);
  const arrivalDelayMs = number(source.arrivalDelayMs, readyDelayMs, maximumTimeMs);
  return Object.freeze({ durationMs, readyDelayMs, arrivalDelayMs });
}
function copyLabel(value: unknown): SpeechForwardLabel {
  const source = record(value, ['kind', 'sampleId'], ['targets', 'observedUntilMs', 'reason']);
  const sampleId = text(source.sampleId);
  if (source.kind === 'complete') {
    record(value, ['kind', 'sampleId', 'targets']);
    return Object.freeze({ kind: 'complete', sampleId, targets: copyTargets(source.targets) });
  }
  if (source.kind === 'censored') {
    record(value, ['kind', 'sampleId', 'observedUntilMs', 'reason']);
    return Object.freeze({ kind: 'censored', sampleId, observedUntilMs: number(source.observedUntilMs, 0, maximumTimeMs), reason: text(source.reason) });
  }
  if (source.kind === 'missing') {
    record(value, ['kind', 'sampleId', 'reason']);
    return Object.freeze({ kind: 'missing', sampleId, reason: text(source.reason) });
  }
  return invalid('LABEL');
}
function features(input: SpeechForwardInputs): number[] {
  const rateUnits = input.unitCount / input.physicalRate;
  return [1, rateUnits, input.pauseCount * input.pauseScale, input.unitCount, input.contention,
    input.queueAheadMs, rateUnits * input.contention, +(input.language === 'zh'), +(input.language === 'ja'), +(input.language === 'en')];
}
function vector(value: unknown): readonly number[] {
  const result = list(value, dimension).map(entry => number(entry));
  if (result.length !== dimension) invalid('DIMENSION');
  return Object.freeze(result);
}
function copyModel(value: unknown): SpeechForwardModel {
  const model = record(value, ['version', 'semantics', 'realProducer', 'featureOrder', 'units', 'lambda', 'means', 'scales', 'weights']);
  if (model.version !== version || model.semantics !== semantics || model.realProducer !== realProducer) invalid('VERSION');
  const order = list(model.featureOrder, dimension);
  if (order.length !== dimension || order.some((entry, index) => entry !== SPEECH_FORWARD_FEATURES[index])) invalid('FEATURE_ORDER');
  const declaredUnits = record(model.units, Object.keys(units));
  if (Object.entries(units).some(([key, value]) => declaredUnits[key] !== value)) invalid('UNITS');
  const lambda = number(model.lambda, 1e-9, 1e9), means = vector(model.means), scales = vector(model.scales);
  if (means[0] !== 0 || scales[0] !== 1 || scales.some(scale => scale <= 0)) invalid('NORMALIZATION');
  const coefficients = record(model.weights, targets);
  const weights = Object.freeze({ durationMs: vector(coefficients.durationMs), readyDelayMs: vector(coefficients.readyDelayMs),
    arrivalDelayMs: vector(coefficients.arrivalDelayMs) });
  return Object.freeze({ version, semantics, realProducer, featureOrder: SPEECH_FORWARD_FEATURES, units, lambda, means, scales, weights });
}
/** Canonical, strict payload: no arbitrary metadata survives export or import. */
export function exportSpeechForwardModel(model: SpeechForwardModel): string { return JSON.stringify(copyModel(model)); }
export function importSpeechForwardModel(json: string): SpeechForwardModel {
  if (typeof json !== 'string' || json.length > 32_768) invalid('JSON');
  return copyModel(JSON.parse(json) as unknown);
}
function solvePositiveDefinite(matrix: number[][], rhs: number[]): number[] {
  const lower = Array.from({ length: dimension }, () => Array<number>(dimension).fill(0));
  for (let row = 0; row < dimension; row++) for (let col = 0; col <= row; col++) {
    let value = matrix[row]![col]!;
    for (let k = 0; k < col; k++) value -= lower[row]![k]! * lower[col]![k]!;
    if (row === col) {
      if (!Number.isFinite(value) || value <= 0) invalid('SINGULAR_SYSTEM');
      lower[row]![col] = Math.sqrt(value);
    } else lower[row]![col] = value / lower[col]![col]!;
  }
  const intermediate = Array<number>(dimension).fill(0), result = Array<number>(dimension).fill(0);
  for (let row = 0; row < dimension; row++) {
    let value = rhs[row]!;
    for (let col = 0; col < row; col++) value -= lower[row]![col]! * intermediate[col]!;
    intermediate[row] = value / lower[row]![row]!;
  }
  for (let row = dimension - 1; row >= 0; row--) {
    let value = intermediate[row]!;
    for (let col = row + 1; col < dimension; col++) value -= lower[col]![row]! * result[col]!;
    result[row] = value / lower[row]![row]!;
  }
  if (result.some(value => !Number.isFinite(value))) invalid('NUMERIC_RESULT');
  return result;
}
/** Minimizes SSE + lambda * sum(non-intercept standardized coefficients squared). */
export function fitSpeechForwardModel(rows: readonly SpeechForwardRow[], lambda = 1) {
  number(lambda, 1e-9, 1e9);
  const counts = { complete: 0, censored: 0, missing: 0 };
  const excludedLabels: SpeechForwardLabel[] = [], ids = new Set<string>();
  const complete: { x: number[]; y: SpeechForwardTargets }[] = [];
  for (const value of list(rows, maximumRows)) {
    const row = record(value, ['inputs', 'label'], ['pcm']);
    const label = copyLabel(row.label), input = copyInputs(row.inputs);
    copyPcm(row.pcm);
    const rawInput = record(row.inputs, ['sampleId'], inputKeys.filter(key => key !== 'sampleId'));
    if (text(rawInput.sampleId) !== label.sampleId || ids.has(label.sampleId)) invalid('SAMPLE_BINDING');
    ids.add(label.sampleId);
    counts[label.kind]++;
    if (label.kind !== 'complete') { excludedLabels.push(label); continue; }
    if (!input) invalid('MISSING_TRAINING_INPUT');
    complete.push({ x: features(input), y: label.targets });
  }
  if (complete.length === 0) invalid('NO_COMPLETE_ROWS');
  const means = Array<number>(dimension).fill(0), scales = Array<number>(dimension).fill(1);
  for (let col = 1; col < dimension; col++) {
    if (complete.every(row => row.x[col] === complete[0]!.x[col])) {
      means[col] = complete[0]!.x[col]!;
      continue;
    }
    means[col] = complete.reduce((sum, row) => sum + row.x[col]!, 0) / complete.length;
    const variance = complete.reduce((sum, row) => sum + (row.x[col]! - means[col]!) ** 2, 0) / complete.length;
    scales[col] = variance === 0 ? 1 : Math.sqrt(variance);
  }
  const gram = Array.from({ length: dimension }, () => Array<number>(dimension).fill(0));
  const rhs = targets.map(() => Array<number>(dimension).fill(0));
  for (const row of complete) {
    const x = row.x.map((value, col) => col === 0 ? 1 : (value - means[col]!) / scales[col]!);
    for (let a = 0; a < dimension; a++) {
      for (let b = 0; b < dimension; b++) gram[a]![b] = gram[a]![b]! + x[a]! * x[b]!;
      for (let target = 0; target < targets.length; target++) rhs[target]![a] = rhs[target]![a]! + x[a]! * row.y[targets[target]!];
    }
  }
  for (let col = 1; col < dimension; col++) gram[col]![col] = gram[col]![col]! + lambda;
  const model = copyModel({ version, semantics, realProducer, featureOrder: SPEECH_FORWARD_FEATURES, units, lambda, means, scales,
    weights: Object.fromEntries(targets.map((target, index) => [target, solvePositiveDefinite(gram, rhs[index]!)])) });
  return Object.freeze({ model, counts: Object.freeze(counts), excludedLabels: Object.freeze(excludedLabels) });
}
/** Bounds are explicit: [0, 24h], then arrival >= ready. Raw regression output remains available. */
export function predictSpeechForward(modelValue: SpeechForwardModel, inputsValue: unknown, pcmValue?: SpeechForwardPcm): SpeechForwardEstimate | SpeechForwardUnknown {
  const model = copyModel(modelValue), input = copyInputs(inputsValue), pcm = copyPcm(pcmValue);
  if (!input) return unknown('MISSING_INPUT');
  const x = features(input).map((value, col) => col === 0 ? 1 : (value - model.means[col]!) / model.scales[col]!);
  const values = targets.map(target => x.reduce((sum, value, col) => sum + value * model.weights[target][col]!, 0));
  if (values.some(value => !Number.isFinite(value))) return unknown('NUMERIC_RANGE');
  const raw = Object.freeze({ durationMs: values[0]!, readyDelayMs: values[1]!, arrivalDelayMs: values[2]! });
  const bound = (value: number) => Math.min(maximumTimeMs, Math.max(0, value));
  const readyDelayMs = bound(raw.readyDelayMs), arrivalDelayMs = Math.max(readyDelayMs, bound(raw.arrivalDelayMs));
  const durationMs = pcm ? 1000 * pcm.frames / pcm.sampleRate : bound(raw.durationMs);
  const result = Object.freeze({ durationMs, readyDelayMs, arrivalDelayMs });
  const constrained = Object.freeze(targets.filter(target => result[target] !== raw[target] && !(target === 'durationMs' && pcm)));
  return Object.freeze({ kind: 'estimate', semantics, realProducer, inputs: input, pcm,
    durationBasis: pcm ? 'pcm' : 'regression', raw, values: result, constrained });
}
/** A sample association is not authenticated provenance. Residual = complete target - public prediction. */
export function speechForwardTeachingError(prediction: SpeechForwardEstimate | SpeechForwardUnknown, rowValue: SpeechForwardRow) {
  const row = record(rowValue, ['inputs', 'label'], ['pcm']), label = copyLabel(row.label);
  if (prediction.kind !== 'estimate' || label.kind !== 'complete') return unknown('INCOMPLETE_LABEL_OR_PREDICTION');
  const input = copyInputs(row.inputs), pcm = copyPcm(row.pcm);
  if (!input || label.sampleId !== input.sampleId || inputKeys.some(key => input[key] !== prediction.inputs[key])
    || (pcm === null) !== (prediction.pcm === null)
    || (pcm && prediction.pcm && (pcm.frames !== prediction.pcm.frames || pcm.sampleRate !== prediction.pcm.sampleRate))
    || prediction.durationBasis !== (pcm ? 'pcm' : 'regression')) return unknown('SAMPLE_MISMATCH');
  const values = copyTargets(prediction.values);
  const residual = Object.freeze({ durationMs: label.targets.durationMs - values.durationMs,
    readyDelayMs: label.targets.readyDelayMs - values.readyDelayMs,
    arrivalDelayMs: label.targets.arrivalDelayMs - values.arrivalDelayMs });
  return Object.freeze({ kind: 'residual' as const, semantics, realProducer, sampleId: input.sampleId, residual });
}

export type SpeechFirstNonSilent = Readonly<{ kind: 'OFFSET'; frameOffset: number }>
  | Readonly<{ kind: 'SILENT' }> | Readonly<{ kind: 'UNKNOWN' }>;
export type SpeechFutureBlock = Readonly<{ clockDomain: string; arrivalAtMonotonicMs?: number | 'UNKNOWN' | null;
  frames?: number | 'UNKNOWN' | null; firstNonSilent: SpeechFirstNonSilent }>;
export type SpeechQueueSnapshot = Readonly<{ clockDomain: string; asOfMonotonicMs: number;
  sampleRate: number; bufferedFrames: number; firstNonSilent: SpeechFirstNonSilent;
  futureBlocks: readonly SpeechFutureBlock[] }>;
type Onset = Readonly<{ kind: 'estimate'; atMonotonicMs: number }> | Readonly<{ kind: 'SILENT' }> | Readonly<{ kind: 'UNKNOWN' }>;
function firstNonSilent(value: unknown, frames: number | 'UNKNOWN'): SpeechFirstNonSilent {
  const source = record(value, ['kind'], ['frameOffset']);
  if (source.kind === 'OFFSET') {
    record(value, ['kind', 'frameOffset']);
    const frameOffset = number(source.frameOffset, 0, 4_294_967_294, true);
    if (frames !== 'UNKNOWN' && frameOffset >= frames) invalid('FIRST_FRAME');
    return Object.freeze({ kind: 'OFFSET', frameOffset });
  }
  record(value, ['kind']);
  if (source.kind !== 'UNKNOWN' && source.kind !== 'SILENT') invalid('FIRST_FRAME');
  return Object.freeze({ kind: source.kind });
}
function onset(marker: SpeechFirstNonSilent, frames: number, start: number, sampleRate: number): Onset {
  if (frames === 0 || marker.kind === 'SILENT') return Object.freeze({ kind: 'SILENT' });
  if (marker.kind === 'UNKNOWN') return Object.freeze({ kind: 'UNKNOWN' });
  return Object.freeze({ kind: 'estimate', atMonotonicMs: start + marker.frameOffset * 1000 / sampleRate });
}
/** FIFO, whole-block arrivals, constant nominal drain. Neither clock declarations nor audio delivery are attested. */
export function projectSpeechForwardTiming(snapshotValue: SpeechQueueSnapshot) {
  const snapshot = record(snapshotValue, ['clockDomain', 'asOfMonotonicMs', 'sampleRate', 'bufferedFrames', 'firstNonSilent', 'futureBlocks']);
  const clockDomain = text(snapshot.clockDomain), now = number(snapshot.asOfMonotonicMs, 0, 1e12);
  const sampleRate = number(snapshot.sampleRate, 1, 384_000, true), bufferedFrames = number(snapshot.bufferedFrames, 0, 4_294_967_295, true);
  const marker = firstNonSilent(snapshot.firstNonSilent, bufferedFrames);
  const noNewArrivals = Object.freeze({ assumption: 'NO_NEW_ARRIVALS' as const,
    emptyAtMonotonicMs: now + bufferedFrames * 1000 / sampleRate, firstNonSilent: onset(marker, bufferedFrames, now, sampleRate) });
  const blocks = list(snapshot.futureBlocks, 64).map(value => {
    const block = record(value, ['clockDomain', 'firstNonSilent'], ['arrivalAtMonotonicMs', 'frames']);
    const arrivalAtMonotonicMs = block.arrivalAtMonotonicMs == null || block.arrivalAtMonotonicMs === 'UNKNOWN'
      ? 'UNKNOWN' : number(block.arrivalAtMonotonicMs, 0, 1e12);
    const frames = block.frames == null || block.frames === 'UNKNOWN' ? 'UNKNOWN' : number(block.frames, 0, 4_294_967_295, true);
    return { clockDomain: text(block.clockDomain), arrivalAtMonotonicMs, frames, firstNonSilent: firstNonSilent(block.firstNonSilent, frames) };
  });
  if (blocks.some(block => block.clockDomain !== clockDomain))
    return Object.freeze({ ...unknown('CLOCK_DOMAIN_MISMATCH'), clockDomain, noNewArrivals });
  if (blocks.some(block => block.arrivalAtMonotonicMs === 'UNKNOWN' || block.frames === 'UNKNOWN'))
    return Object.freeze({ ...unknown('MISSING_FUTURE'), clockDomain, noNewArrivals });
  // Only compare/subtract arrival times after the same-domain and complete-data checks.
  const known = blocks.map(block => ({ ...block, arrivalAtMonotonicMs: block.arrivalAtMonotonicMs as number, frames: block.frames as number }))
    .sort((a, b) => a.arrivalAtMonotonicMs - b.arrivalAtMonotonicMs);
  if (known.some(block => block.arrivalAtMonotonicMs < now)) invalid('PAST_ARRIVAL');
  let at = now, queued = bufferedFrames, firstDepletion: number | null = bufferedFrames === 0 ? now : null;
  let first = noNewArrivals.firstNonSilent;
  for (const block of known) {
    if (block.frames === 0) continue; // An empty packet cannot postpone the final queue depletion.
    const emptyAt = at + queued * 1000 / sampleRate;
    if (block.arrivalAtMonotonicMs >= emptyAt) {
      firstDepletion ??= emptyAt;
      queued = 0;
    } else queued = Math.max(0, queued - (block.arrivalAtMonotonicMs - at) * sampleRate / 1000);
    at = block.arrivalAtMonotonicMs;
    if (first.kind === 'SILENT') first = onset(block.firstNonSilent, block.frames, at + queued * 1000 / sampleRate, sampleRate);
    queued += block.frames;
  }
  const emptyAtMonotonicMs = at + queued * 1000 / sampleRate;
  return Object.freeze({ kind: 'estimate' as const, semantics, realProducer, clockDomain, noNewArrivals,
    firstDepletionAtMonotonicMs: firstDepletion ?? emptyAtMonotonicMs, emptyAtMonotonicMs, firstNonSilent: first });
}
