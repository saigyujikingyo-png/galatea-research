import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  fitSpeechForwardModel, predictSpeechForward, exportSpeechForwardModel, importSpeechForwardModel,
  speechForwardTeachingError, projectSpeechForwardTiming,
} from '../src/speech-forward-model.ts';
import type {
  SpeechForwardInputs, SpeechForwardRow, SpeechForwardTargets, SpeechQueueSnapshot, SpeechFutureBlock,
} from '../src/speech-forward-model.ts';

const input = (sampleId: string, queueAheadMs = 0): SpeechForwardInputs => ({ sampleId, unitCount: 10,
  physicalRate: 1, pauseCount: 1, pauseScale: 1, language: 'zh', contention: 0, queueAheadMs });
function row(sampleId: string, queueAheadMs: number, targets: SpeechForwardTargets): SpeechForwardRow {
  return { inputs: input(sampleId, queueAheadMs), label: { kind: 'complete', sampleId, targets } };
}
const training = () => [row('a', 0, { durationMs: 5, readyDelayMs: 2, arrivalDelayMs: 22 }),
  row('b', 10, { durationMs: 5, readyDelayMs: 12, arrivalDelayMs: 32 })];
const close = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-10, `${actual} != ${expected}`);
function estimate(inputs: unknown = input('probe'), pcm?: { frames: number; sampleRate: number }) {
  const value = predictSpeechForward(fitSpeechForwardModel(training()).model, inputs, pcm);
  assert.equal(value.kind, 'estimate');
  if (value.kind !== 'estimate') throw new Error('expected estimate');
  return value;
}

test('ridge agrees with a hand-solved two-point system; intercept is unpenalized', () => {
  // Only queue varies: standardized x=[-1,1], intercept=7, slope=10/(2+lambda).
  const fitted = fitSpeechForwardModel(training());
  assert.deepEqual(fitted.counts, { complete: 2, censored: 0, missing: 0 });
  const predicted = predictSpeechForward(fitted.model, input('probe'));
  assert.equal(predicted.kind, 'estimate');
  if (predicted.kind !== 'estimate') return;
  close(predicted.values.readyDelayMs, 11 / 3);
  close(predicted.values.arrivalDelayMs, 71 / 3);
  close(predicted.values.durationMs, 5);
  close(fitted.model.weights.readyDelayMs[0]!, 7);
  close(fitted.model.weights.readyDelayMs[5]!, 10 / 3);
  assert.equal(fitted.model.scales[1], 1);
  assert.equal(fitted.model.means[0], 0);
  assert.equal(fitted.model.scales[0], 1);
});

test('normalization is train-only; exclusions retain censor metadata without becoming targets', () => {
  const excluded: SpeechForwardRow[] = [
    { inputs: input('cut', 3_600_000), label: { kind: 'censored', sampleId: 'cut', observedUntilMs: 123, reason: 'synthetic-cutoff' } },
    { inputs: input('absent', 3_600_000), label: { kind: 'missing', sampleId: 'absent', reason: 'synthetic-no-label' } },
  ];
  const fitted = fitSpeechForwardModel([...training(), ...excluded]);
  assert.deepEqual(fitted.counts, { complete: 2, censored: 1, missing: 1 });
  assert.deepEqual(fitted.excludedLabels, excluded.map(value => value.label));
  assert.equal(fitted.model.means[5], 5);
  assert.equal(fitted.model.scales[5], 5);
  const before = exportSpeechForwardModel(fitted.model);
  predictSpeechForward(fitted.model, input('heldout', 1_000_000));
  assert.equal(exportSpeechForwardModel(fitted.model), before);
  assert.throws(() => fitSpeechForwardModel(excluded), /NO_COMPLETE_ROWS/);
});

test('fitting and prediction preserve inputs; results and reloaded parameters are frozen', () => {
  const rows = training(), before = JSON.stringify(rows), fitted = fitSpeechForwardModel(rows);
  const known = input('probe'), pcm = { frames: 441, sampleRate: 44_100 };
  const predicted = predictSpeechForward(fitted.model, known, pcm);
  assert.equal(JSON.stringify(rows), before);
  assert.deepEqual(known, input('probe'));
  assert.deepEqual(pcm, { frames: 441, sampleRate: 44_100 });
  assert.ok(Object.isFrozen(fitted.model.weights.durationMs));
  assert.ok(Object.isFrozen(fitted.model.means));
  assert.ok(Object.isFrozen(predicted));
  if (predicted.kind === 'estimate') {
    assert.ok(Object.isFrozen(predicted.inputs));
    assert.ok(Object.isFrozen(predicted.pcm));
    assert.notEqual(predicted.inputs, known);
  }
  const json = exportSpeechForwardModel(fitted.model), reloaded = importSpeechForwardModel(json);
  assert.equal(exportSpeechForwardModel(reloaded), json);
  assert.deepEqual(predictSpeechForward(reloaded, known, pcm), predicted);
});

test('missing inputs remain UNKNOWN, while malformed supplied numbers and labels are rejected', () => {
  const fitted = fitSpeechForwardModel(training()).model;
  for (const unknownInput of [null, { ...input('p'), unitCount: null }, { ...input('p'), physicalRate: undefined }])
    assert.equal(predictSpeechForward(fitted, unknownInput).kind, 'UNKNOWN');
  for (const badInput of [{ ...input('p'), contention: NaN }, { ...input('p'), physicalRate: 0 },
    { ...input('p'), unitCount: -1 }, { ...input('p'), contention: 1.1 }, { ...input('p'), language: 'mixed' }])
    assert.throws(() => predictSpeechForward(fitted, badInput), /INVALID_SPEECH_FORWARD/);
  assert.throws(() => fitSpeechForwardModel([row('bad', 0, { durationMs: -1, readyDelayMs: 1, arrivalDelayMs: 2 })]));
  assert.throws(() => fitSpeechForwardModel([row('bad', 0, { durationMs: 1, readyDelayMs: 2, arrivalDelayMs: 1 })]));
  assert.throws(() => fitSpeechForwardModel([training()[0]!, training()[0]!]));
  assert.throws(() => fitSpeechForwardModel(Array(4097).fill(training()[0]!)));
  assert.throws(() => fitSpeechForwardModel(training(), 0));
  const mismatch = { ...training()[0]!, label: { kind: 'missing' as const, sampleId: 'other', reason: 'missing' } };
  assert.throws(() => fitSpeechForwardModel([mismatch]), /SAMPLE_BINDING/);
});

test('strict model payload rejects unknown metadata, bad shape, nonfinite values and illegal semantics', () => {
  const json = exportSpeechForwardModel(fitSpeechForwardModel(training()).model);
  const mutations = [
    (m: any) => { m.played = true; }, (m: any) => { m.version = 'future'; },
    (m: any) => { m.realProducer = 'KNOWN'; }, (m: any) => { m.lambda = 0; },
    (m: any) => { m.scales[2] = 0; }, (m: any) => { m.means[0] = 1; },
    (m: any) => { m.weights.durationMs.pop(); }, (m: any) => { m.weights.other = []; },
    (m: any) => { m.featureOrder.reverse(); }, (m: any) => { m.units.time = 'seconds'; },
    (m: any) => { m.weights.durationMs[0] = Infinity; },
  ];
  for (const mutate of mutations) {
    const changed = JSON.parse(json); mutate(changed);
    assert.throws(() => importSpeechForwardModel(JSON.stringify(changed)));
    assert.throws(() => exportSpeechForwardModel(changed));
  }
});

test('public predictions expose raw results and explicit nonnegative/ordered constraints', () => {
  const payload = JSON.parse(exportSpeechForwardModel(fitSpeechForwardModel(training()).model));
  payload.weights.durationMs = [-2, ...Array(9).fill(0)];
  payload.weights.readyDelayMs = [10, ...Array(9).fill(0)];
  payload.weights.arrivalDelayMs = [3, ...Array(9).fill(0)];
  const prediction = predictSpeechForward(importSpeechForwardModel(JSON.stringify(payload)), input('p'));
  assert.equal(prediction.kind, 'estimate');
  if (prediction.kind !== 'estimate') return;
  assert.deepEqual(prediction.raw, { durationMs: -2, readyDelayMs: 10, arrivalDelayMs: 3 });
  assert.deepEqual(prediction.values, { durationMs: 0, readyDelayMs: 10, arrivalDelayMs: 10 });
  assert.deepEqual(prediction.constrained, ['durationMs', 'arrivalDelayMs']);
  assert.equal(prediction.realProducer, 'MISSING');
});

test('complete PCM gives exact duration; residual binds sample, features, PCM and prediction basis', () => {
  const pcm = { frames: 441, sampleRate: 44_100 }, predicted = estimate(input('pcm'), pcm);
  assert.equal(predicted.durationBasis, 'pcm');
  assert.equal(predicted.values.durationMs, 10);
  close(predicted.raw.durationMs, 5);
  const labeled: SpeechForwardRow = { ...row('pcm', 0, { durationMs: 12, readyDelayMs: 4, arrivalDelayMs: 25 }), pcm };
  const error = speechForwardTeachingError(predicted, labeled);
  assert.equal(error.kind, 'residual');
  if (error.kind === 'residual') close(error.residual.durationMs, 2);
  for (const other of [{ ...labeled, pcm: { frames: 882, sampleRate: 44_100 } },
    { ...labeled, inputs: { ...labeled.inputs, contention: 0.1 } },
    { ...labeled, label: { kind: 'missing' as const, sampleId: 'pcm', reason: 'absent' } },
    { ...labeled, label: { kind: 'censored' as const, sampleId: 'pcm', observedUntilMs: 1, reason: 'cut' } }])
    assert.equal(speechForwardTeachingError(predicted, other).kind, 'UNKNOWN');
  const { pcm: _pcm, ...withoutPcm } = labeled;
  assert.equal(speechForwardTeachingError(predicted, withoutPcm).kind, 'UNKNOWN');
  assert.equal(speechForwardTeachingError(predicted, { ...labeled,
    label: { ...labeled.label, sampleId: 'different-sample' } }).kind, 'UNKNOWN');
  assert.throws(() => estimate(input('bad'), { frames: 1.5, sampleRate: 48_000 }));
  assert.throws(() => estimate(input('bad'), { frames: 1, sampleRate: 0 }));
});

test('teaching residual rejects nonfinite, incomplete, extra-key and accessor prediction targets', () => {
  const predicted = estimate(input('bounded'));
  const labeled = row('bounded', 0, { durationMs: 5, readyDelayMs: 2, arrivalDelayMs: 22 });
  assert.equal(speechForwardTeachingError(predicted, labeled).kind, 'residual');
  const reject = (values: unknown) => assert.throws(() => speechForwardTeachingError(
    { ...predicted, values: values as SpeechForwardTargets }, labeled), /INVALID_SPEECH_FORWARD/);
  for (const target of ['durationMs', 'readyDelayMs', 'arrivalDelayMs'] as const) {
    for (const invalid of [NaN, Infinity, -Infinity]) reject({ ...predicted.values, [target]: invalid });
    const missing: Record<string, number> = { ...predicted.values };
    delete missing[target];
    reject(missing);
  }
  reject(null);
  reject({ ...predicted.values, extra: 1 });
  let getterCalls = 0;
  const accessor = { ...predicted.values };
  Object.defineProperty(accessor, 'durationMs', { enumerable: true, get() { getterCalls++; return 5; } });
  reject(accessor);
  assert.equal(getterCalls, 0);
});

const silent = { kind: 'SILENT' } as const, unknownMarker = { kind: 'UNKNOWN' } as const;
function queue(overrides: Partial<SpeechQueueSnapshot> = {}): SpeechQueueSnapshot {
  return { clockDomain: 'synthetic-clock', asOfMonotonicMs: 0, sampleRate: 1000, bufferedFrames: 100,
    firstNonSilent: silent, futureBlocks: [], ...overrides };
}
function block(arrivalAtMonotonicMs: number, frames: number, frameOffset = 0): SpeechFutureBlock {
  return { clockDomain: 'synthetic-clock', arrivalAtMonotonicMs, frames, firstNonSilent: { kind: 'OFFSET', frameOffset } };
}

test('no-new-arrivals baseline is Q/Fs, with an explicit non-silent frame offset', () => {
  const projection = projectSpeechForwardTiming(queue({ asOfMonotonicMs: 100, sampleRate: 48_000,
    bufferedFrames: 24_000, firstNonSilent: { kind: 'OFFSET', frameOffset: 2400 } }));
  assert.equal(projection.kind, 'estimate');
  if (projection.kind !== 'estimate') return;
  assert.equal(projection.emptyAtMonotonicMs, 600);
  assert.equal(projection.firstDepletionAtMonotonicMs, 600);
  assert.deepEqual(projection.firstNonSilent, { kind: 'estimate', atMonotonicMs: 150 });
  assert.equal(projection.noNewArrivals.assumption, 'NO_NEW_ARRIVALS');
});

test('late whole-block arrival does not accrue playback debt through underflow', () => {
  const projection = projectSpeechForwardTiming(queue({ futureBlocks: [block(1000, 100, 10)] }));
  assert.equal(projection.kind, 'estimate');
  if (projection.kind !== 'estimate') return;
  assert.equal(projection.firstDepletionAtMonotonicMs, 100);
  assert.equal(projection.emptyAtMonotonicMs, 1100);
  assert.deepEqual(projection.firstNonSilent, { kind: 'estimate', atMonotonicMs: 1010 });
});

test('queued silence occupies time; an arrival does not jump ahead of buffered frames', () => {
  const projection = projectSpeechForwardTiming(queue({ asOfMonotonicMs: 1000, bufferedFrames: 800,
    futureBlocks: [block(1200, 100, 10)] }));
  assert.equal(projection.kind, 'estimate');
  if (projection.kind !== 'estimate') return;
  assert.equal(projection.emptyAtMonotonicMs, 1900);
  assert.deepEqual(projection.firstNonSilent, { kind: 'estimate', atMonotonicMs: 1810 });
});

test('an earlier unknown onset cannot be replaced by a later known offset', () => {
  for (const snapshot of [queue({ firstNonSilent: unknownMarker, futureBlocks: [block(1000, 100, 10)] }),
    queue({ futureBlocks: [{ ...block(100, 100), firstNonSilent: unknownMarker }, block(200, 100)] })]) {
    const projection = projectSpeechForwardTiming(snapshot);
    assert.equal(projection.kind, 'estimate');
    if (projection.kind === 'estimate') assert.deepEqual(projection.firstNonSilent, unknownMarker);
  }
  const fullySilent = projectSpeechForwardTiming(queue());
  if (fullySilent.kind === 'estimate') assert.deepEqual(fullySilent.firstNonSilent, silent);
});

test('cross-domain and incomplete future arrivals retain only the conditional baseline', () => {
  for (const future of [{ ...block(0, 10), clockDomain: 'other-clock' },
    { ...block(2000, 10), arrivalAtMonotonicMs: 'UNKNOWN' as const },
    { ...block(2000, 10), arrivalAtMonotonicMs: null },
    { clockDomain: 'synthetic-clock', firstNonSilent: unknownMarker },
    { ...block(2000, 10), frames: 'UNKNOWN' as const }]) {
    const projection = projectSpeechForwardTiming(queue({ asOfMonotonicMs: 1000, futureBlocks: [future] }));
    assert.equal(projection.kind, 'UNKNOWN');
    assert.equal(projection.noNewArrivals.emptyAtMonotonicMs, 1100);
    assert.equal(Object.hasOwn(projection, 'emptyAtMonotonicMs'), false);
  }
});

test('sorting is nonmutating, zero-frame packets do not postpone depletion, invalid offsets reject', () => {
  const snapshot = queue({ futureBlocks: [block(300, 100), block(50, 100),
    { ...block(5000, 0), firstNonSilent: silent }] });
  const before = JSON.stringify(snapshot), projection = projectSpeechForwardTiming(snapshot);
  assert.equal(JSON.stringify(snapshot), before);
  assert.equal(projection.kind, 'estimate');
  if (projection.kind === 'estimate') {
    assert.equal(projection.firstDepletionAtMonotonicMs, 200);
    assert.equal(projection.emptyAtMonotonicMs, 400);
    assert.deepEqual(projection.firstNonSilent, { kind: 'estimate', atMonotonicMs: 100 });
  }
  assert.throws(() => projectSpeechForwardTiming(queue({ firstNonSilent: { kind: 'OFFSET', frameOffset: 100 } })));
  assert.throws(() => projectSpeechForwardTiming(queue({ sampleRate: 0 })));
});
