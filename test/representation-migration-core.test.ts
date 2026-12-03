import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  fitRepresentationMigration as fit, projectRepresentation as project,
  exportRepresentationMigration as encode, importRepresentationMigration as decode,
  evaluateRepresentationMigration as evaluate, RepresentationMigrationError,
} from '../src/representation-migration-core.ts';
import type {
  Anchor, Feature, FitInput, FitResult, FixedTaskReadout, MigrationFailureCode,
  RepresentationSpace, EvaluationOptions,
} from '../src/representation-migration-core.ts';

const LAMBDA = 1e-6, SEED = 20261105;
const TRAIN = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
const HELD = [[-1.5, -0.5], [-0.5, 1.5], [0.75, -1.25], [1.5, 0.5], [1, 1], [-1, -1]];
function close(actual: number, expected: number, tolerance = 1e-12): void {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    `Expected ${actual} within ${tolerance} of ${expected}`);
}
function paired(prefix: string, i: number, x: readonly number[], y: readonly number[],
  s: RepresentationSpace, t: RepresentationSpace): Anchor {
  const id = `${prefix}/${String(i).padStart(3, '0')}`;
  const metadata = { identity: `identity/${id}`, sourceRef: { id: `source/${id}`, revision: 1 } };
  return { familyId: `${prefix}/${i}`,
    source: { ...metadata, sourceRef: { ...metadata.sourceRef }, spaceId: s.id, values: [...x] },
    target: { ...metadata, sourceRef: { ...metadata.sourceRef }, spaceId: t.id, values: [...y] } };
}
function affine(name: string, train: number[][], held: number[][], w: number[][], bias: number[]) {
  const sourceSpace = { id: `${name}/source-v1`, dimension: w.length };
  const targetSpace = { id: `${name}/target-v2`, dimension: bias.length };
  const target = (x: number[]) => bias.map((b, j) => x.reduce((total, value, i) => total + value * w[i]![j]!, b));
  return { sourceSpace, targetSpace, lambda: LAMBDA,
    anchors: train.map((x, i) => paired(`${name}/train`, i, x, target(x), sourceSpace, targetSpace)),
    heldout: held.map((x, i) => paired(`${name}/held`, i, x, target(x), sourceSpace, targetSpace)) };
}
function positive() { return affine('affine', TRAIN, HELD, [[0, -2], [1, 0]], [0.75, -0.25]); }
function fitted(input: FitInput): Extract<FitResult, { ok: true }> {
  const result = fit(input);
  if (!result.ok) assert.fail(`${result.error.code}: ${result.error.message}`);
  return result;
}
function fails(input: FitInput, code: MigrationFailureCode): void {
  const result = fit(input);
  if (result.ok) assert.fail(`Expected ${code}, got a model`);
  assert.equal(result.error.code, code);
}
const throwsCode = (code: MigrationFailureCode) => (error: unknown) =>
  error instanceof RepresentationMigrationError && error.code === code;
function task(target: RepresentationSpace): FixedTaskReadout {
  return { id: 'fixed-mixed-two-output-v1', targetSpaceId: target.id,
    weights: Array.from({ length: target.dimension }, (_, i) => i === 0 ? [1, -0.5] : i === 1 ? [0.25, 1] : [0, 0]),
    bias: [0.125, -0.125] };
}
function options(target: RepresentationSpace): EvaluationOptions {
  return { neighborK: 1, randomSeed: SEED, taskReadout: task(target) };
}

// Consumer-shaped synthetic memory retrieval; no shared consumer is imported or connected.
function retrieve(query: Feature, gallery: readonly Feature[]): string {
  const score = (candidate: Feature) => {
    const d = Math.hypot(...query.values) * Math.hypot(...candidate.values);
    return d === 0 ? 0 : query.values.reduce((s, x, j) => s + x * candidate.values[j]!, 0) / d;
  };
  return gallery.filter(g => g.identity !== query.identity)
    .sort((a, b) => score(b) - score(a) || (a.identity < b.identity ? -1 : a.identity > b.identity ? 1 : 0))[0]!.identity;
}

test('centered, divided-by-n ridge matches an analytic oracle and row replication', () => {
  const f = affine('oracle', [[1], [3]], [[4], [5]], [[2]], [2]);
  const a = fitted({ ...f, lambda: 1 });
  close(a.model.sourceMean[0]!, 2); close(a.model.targetMean[0]!, 6);
  close(a.model.weights[0]![0]!, 1); close(a.diagnostics.trainingResidualRmse, 1);
  close(a.diagnostics.regularizedObjective, 2);
  close(project(a.model, f.heldout[0]!.source).values[0]!, 8);
  const doubled = [...f.anchors, ...f.anchors.map((v, i) => paired('oracle/replica', i,
    v.source.values, v.target.values, f.sourceSpace, f.targetSpace))];
  const b = fitted({ ...f, anchors: doubled, lambda: 1 });
  close(b.model.weights[0]![0]!, 1);
  close(b.diagnostics.regularizedObjective, 2);
  const fixed = { id: 'fixed-scalar-times-ten', targetSpaceId: f.targetSpace.id, weights: [[10]], bias: [7] };
  const report = evaluate(a.model, f.heldout, { neighborK: 1, randomSeed: SEED, taskReadout: fixed });
  close(report.metrics.learned.targetMse, 6.5);
  close(report.metrics.learned.taskReadoutRmse, 10 * Math.sqrt(6.5));
  assert.equal(report.metrics.learned.taskArgmaxAgreement, null);
});

test('rotated affine features align to a common target gallery and fixed task outputs', () => {
  const f = positive(), original = JSON.stringify(f), { model } = fitted(f);
  const report = evaluate(model, f.heldout, options(f.targetSpace));
  const learned = report.metrics.learned;
  assert.ok(learned.targetMse < 1e-10);
  for (const baseline of [report.metrics.UNMAPPED, report.metrics.SEEDED_RANDOM]) {
    assert.ok(learned.targetMse < baseline.targetMse * 1e-6);
    assert.ok(learned.taskReadoutRmse < baseline.taskReadoutRmse * 1e-3);
  }
  assert.equal(learned.cosineNeighborTopKOverlap, 1);
  assert.equal(report.metrics.UNMAPPED.cosineNeighborTopKOverlap, 0);
  assert.equal(learned.taskArgmaxAgreement, 1);
  assert.ok(report.metrics.UNMAPPED.taskArgmaxAgreement! < 1);
  assert.equal(report.baselineDefinitions.UNMAPPED, 'SAME_DIMENSION_COORDINATES');
  const expectedNeighbors = [5, 0, 3, 4, 3, 0];
  for (let i = 0; i < f.heldout.length; i++) {
    const a = f.heldout[i]!, p = project(model, a.source);
    assert.equal(retrieve(p, f.heldout.map(v => v.target)), f.heldout[expectedNeighbors[i]!]!.target.identity);
    assert.equal(p.identity, a.source.identity); assert.deepEqual(p.sourceRef, a.source.sourceRef);
    assert.equal(p.spaceId, f.targetSpace.id); assert.deepEqual(p.targetSpace, f.targetSpace);
    assert.deepEqual(Object.keys(p).sort(), ['identity', 'sourceRef', 'spaceId', 'targetSpace', 'values']);
  }
  assert.equal(JSON.stringify(f), original);
  assert.deepEqual(evaluate(model, [...f.heldout].reverse(), options(f.targetSpace)), report);
});

test('a small source produces every one of 384 continuous reconstruction coordinates', () => {
  const w = [Array.from({ length: 384 }, (_, j) => (j % 7 - 3) / 5),
    Array.from({ length: 384 }, (_, j) => (j % 11 - 5) / 7)];
  const bias = Array.from({ length: 384 }, (_, j) => (j % 5 - 2) / 9);
  const f = affine('wide', TRAIN, HELD, w, bias), original = JSON.stringify(f), { model } = fitted(f);
  assert.equal(model.weights.length, 2);
  assert.ok(model.weights.every(row => row.length === 384));
  for (const a of f.heldout) {
    const p = project(model, a.source);
    assert.equal(p.values.length, 384); assert.equal(p.targetSpace.dimension, 384);
    assert.equal(p.spaceId, f.targetSpace.id); assert.equal(p.identity, a.source.identity);
    assert.deepEqual(p.sourceRef, a.source.sourceRef);
    for (let j = 0; j < 384; j++) close(p.values[j]!, a.target.values[j]!, 1e-5);
    // A fixed full-width continuous decoder consumes projected values directly.
    const reconstruct = (v: readonly number[]) => v.reduce((s, x, j) => s + x * (j % 13 - 6) / 384, 0);
    close(reconstruct(p.values), reconstruct(a.target.values), 1e-5);
  }
  const report = evaluate(model, f.heldout, options(f.targetSpace));
  assert.equal(report.baselineDefinitions.UNMAPPED, 'ZERO_PAD');
  assert.ok(report.metrics.learned.targetMse < report.metrics.UNMAPPED.targetMse * 1e-6);
  assert.equal(JSON.stringify(f), original);
  const restored = decode(encode(model));
  assert.deepEqual(project(restored, f.heldout[0]!.source), project(model, f.heldout[0]!.source));
});

test('rectangular reduction learns all source coordinates; truncation is only a baseline', () => {
  const train = [[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]];
  const held = [[1, 0.5, -1], [-0.5, 1, 1], [0.5, -1, 0.25], [-1, -0.5, 1]];
  const f = affine('down', train, held, [[1, 2], [-2, 0.5], [0.5, -1]], [0.3, -0.7]);
  const { model } = fitted(f), report = evaluate(model, f.heldout, options(f.targetSpace));
  assert.equal(report.baselineDefinitions.UNMAPPED, 'TRUNCATE');
  assert.ok(report.metrics.learned.targetMse < 1e-10);
  assert.equal(model.weights.length, 3); assert.equal(model.weights[2]!.length, 2);
  assert.throws(() => project(model, { ...f.heldout[0]!.source, values: [1, 0.5] }), throwsCode('DIMENSION_MISMATCH'));
});

test('near-rank-deficient and underdetermined designs are regularized, with honest diagnostics', () => {
  const t = [-3, -2, -1, 1, 2, 3];
  const x = t.map((v, i) => [v, v + (i % 2 === 0 ? 1 : -1) * 1e-14, 7]);
  const f = affine('near-rank', x, [[0.5, 0.5, 7], [1.5, 1.5, 7]], [[2], [0], [0]], [1]);
  const a = fitted(f);
  assert.equal(a.diagnostics.sourceCenteredRankEstimate, 1);
  assert.ok(a.diagnostics.trainingResidualRmse < 1e-5);
  assert.ok(a.diagnostics.augmentedCondition2UpperBound > 1);
  assert.ok(a.diagnostics.scaledAugmentedQrMinAbsDiagonal > 0);
  for (const value of Object.values(a.diagnostics)) if (typeof value === 'number') assert.ok(Number.isFinite(value));
  const small = affine('under', [[1, 2, 3, 4], [-1, -2, -3, -4]], [[0, 1, 1, 0], [1, 0, 1, 0]],
    [[3], [0], [0], [0]], [0]);
  const b = fitted(small);
  assert.equal(b.diagnostics.underdetermined, true);
  assert.equal(b.diagnostics.sourceCenteredRankEstimate, 1);
  fails({ ...small, anchors: small.anchors.slice(0, 1) }, 'INSUFFICIENT_ANCHORS');
});

test('the frozen nonlinear negative is worse than UNMAPPED without changing seed or lambda', () => {
  const s = { id: 'nonlinear/source-v1', dimension: 1 }, t = { id: 'nonlinear/target-v2', dimension: 1 };
  const make = (split: string, xs: number[]) => xs.map((x, i) => paired(`nonlinear/${split}`, i, [x], [x * x], s, t));
  const { model } = fitted({ sourceSpace: s, targetSpace: t, lambda: LAMBDA, anchors: make('train', [-2, -1, 1, 2]) });
  const readout = { id: 'fixed-square-sign-readout', targetSpaceId: t.id, weights: [[1, -1]], bias: [0, 0] };
  const report = evaluate(model, make('held', [1.1, 1.2, 1.3]), { neighborK: 1, randomSeed: SEED, taskReadout: readout });
  assert.ok(report.metrics.learned.targetMse >= report.metrics.UNMAPPED.targetMse);
  assert.ok(report.metrics.learned.taskReadoutRmse >= report.metrics.UNMAPPED.taskReadoutRmse);
  close(model.weights[0]![0]!, 0);
  close(model.targetMean[0]!, 2.5);
  // Positive scalar targets yield cosine ties: this fixture cannot establish retrieval quality.
  assert.equal(report.randomSeed, SEED); assert.equal(model.lambda, LAMBDA);
});

test('missing, degenerate, mismatched and nonfinite anchors fail explicitly', () => {
  const f = positive(), a = f.anchors[0]!;
  const replaceFirst = (replacement: Anchor): FitInput => ({ ...f, anchors: [replacement, ...f.anchors.slice(1)] });
  fails({ ...f, anchors: [] }, 'INSUFFICIENT_ANCHORS');
  for (const lambda of [0, -1, NaN, Infinity]) fails({ ...f, lambda }, 'INVALID_LAMBDA');
  fails({ ...f, sourceSpace: { ...f.sourceSpace, dimension: 0 } }, 'INVALID_SPACE');
  fails({ ...f, targetSpace: { ...f.targetSpace, id: f.sourceSpace.id } }, 'INVALID_SPACE');
  fails(replaceFirst({ ...a, source: { ...a.source, values: [1] } }), 'DIMENSION_MISMATCH');
  fails(replaceFirst({ ...a, target: { ...a.target, values: [1, 2, 3] } }), 'DIMENSION_MISMATCH');
  fails(replaceFirst({ ...a, source: { ...a.source, spaceId: f.targetSpace.id } }), 'SPACE_MISMATCH');
  fails(replaceFirst({ ...a, target: { ...a.target, identity: 'different-identity' } }), 'PAIR_IDENTITY_MISMATCH');
  fails(replaceFirst({ ...a, target: { ...a.target, sourceRef: { ...a.target.sourceRef, revision: 2 } } }), 'PAIR_SOURCE_REF_MISMATCH');
  fails(replaceFirst({ ...a, target: { ...a.target, sourceRef: { ...a.target.sourceRef, id: 'different-ref' } } }), 'PAIR_SOURCE_REF_MISMATCH');
  fails(replaceFirst({ ...a, source: { ...a.source, sourceRef: { ...a.source.sourceRef, revision: 0 } } }), 'INVALID_INPUT');
  fails(replaceFirst({ ...a, source: { ...a.source, values: [NaN, 1] } }), 'NON_FINITE_INPUT');
  fails(replaceFirst({ ...a, target: { ...a.target, values: [Infinity, 1] } }), 'NON_FINITE_INPUT');
  fails({ ...f, anchors: f.anchors.map(v => ({ ...v, source: { ...v.source, values: [1, 1] } })) }, 'DEGENERATE_SOURCE');
  fails({ ...f, anchors: f.anchors.map(v => ({ ...v, target: { ...v.target, values: [2, 2] } })) }, 'DEGENERATE_TARGET');
  fails({ ...f, anchors: [a, { ...a, familyId: 'renamed-family' }] }, 'DUPLICATE_ANCHOR');
});

test('unstable numerical scales are failures, never identity fallbacks', () => {
  const singular = affine('tiny-lambda', [[-1, -1], [1, 1]], [[0, 0], [2, 2]], [[2], [0]], [0]);
  fails({ ...singular, lambda: Number.MIN_VALUE }, 'NUMERICAL_INSTABILITY');
  const huge = affine('overflow', [[-1e308, -1e308], [1e308, 1e308]], [[0, 0], [1, 1]], [[0.5], [0.5]], [0]);
  fails(huge, 'NUMERICAL_INSTABILITY');
  const f = positive(), { model } = fitted(f);
  const excessive = { ...model, weights: [[Number.MAX_VALUE, 0], [Number.MAX_VALUE, 1]] };
  assert.throws(() => project(excessive, { ...f.heldout[0]!.source, values: [2, 2] }), throwsCode('NUMERICAL_INSTABILITY'));
});

test('a nonzero centered source norm cannot underflow to zero in fit diagnostics', () => {
  const sourceSpace = { id: 'underflow-fit/source-v1', dimension: 4 };
  const targetSpace = { id: 'underflow-fit/target-v2', dimension: 1 };
  const anchors = [
    paired('underflow-fit/train', 0, [-2 * Number.MIN_VALUE, 0, 0, 0], [-1], sourceSpace, targetSpace),
    paired('underflow-fit/train', 1, [2 * Number.MIN_VALUE, 0, 0, 0], [1], sourceSpace, targetSpace),
  ];
  fails({ sourceSpace, targetSpace, anchors, lambda: 1 }, 'NUMERICAL_INSTABILITY');
});

test('nonzero residuals cannot underflow to zero during vector or task RMSE normalization', () => {
  const f = affine('underflow-eval', [[-1], [1]], [[0], [0]], [[1, 0]], [0, 0]);
  const { model } = fitted(f);
  const held = f.heldout.map((a, i) => ({ ...a,
    target: { ...a.target, values: i === 0 ? [Number.MIN_VALUE, 0] : [0, 0] } }));
  const taskReadout = { id: 'underflow-scalar-readout', targetSpaceId: f.targetSpace.id,
    weights: [[1], [0]], bias: [0] };
  assert.throws(() => evaluate(model, held, { neighborK: 1, randomSeed: SEED, taskReadout }),
    throwsCode('NUMERICAL_INSTABILITY'));

  // Keep embedding MSE representable so the same guard is exercised by taskReadoutRmse.
  const taskHeld = held.map((a, i) => ({ ...a,
    target: { ...a.target, values: i === 0 ? [Number.MIN_VALUE, 1] : [0, 0] } }));
  const taskOnly = { id: 'underflow-two-output-readout', targetSpaceId: f.targetSpace.id,
    weights: [[1, 0], [0, 0]], bias: [0, 0] };
  assert.throws(() => evaluate(model, taskHeld, { neighborK: 1, randomSeed: SEED, taskReadout: taskOnly }),
    throwsCode('NUMERICAL_INSTABILITY'));
});

test('stable train order and plain numeric export/import reproduce the model and reports', () => {
  const f = positive(), original = JSON.stringify(f), a = fitted(f);
  const b = fitted({ ...f, anchors: [...f.anchors].reverse() });
  assert.equal(encode(a.model), encode(b.model));
  assert.deepEqual(a.diagnostics, b.diagnostics);
  const serialized = encode(a.model), restored = decode(serialized);
  assert.equal(encode(restored), serialized);
  assert.deepEqual(restored, a.model);
  assert.deepEqual(evaluate(restored, f.heldout, options(f.targetSpace)), evaluate(a.model, f.heldout, options(f.targetSpace)));
  assert.equal(JSON.stringify(f), original);
  assert.throws(() => decode('{'), throwsCode('INVALID_MODEL'));
  assert.throws(() => decode(JSON.stringify({ ...restored, format: 'other-format' })), throwsCode('INVALID_MODEL'));
  assert.throws(() => decode(JSON.stringify({ ...restored, sourceMean: [1] })), throwsCode('DIMENSION_MISMATCH'));
  assert.throws(() => decode(JSON.stringify({ ...restored, weights: [[1, 2], [3]] })), throwsCode('DIMENSION_MISMATCH'));
  assert.throws(() => decode(JSON.stringify({ ...restored, weights: [[null, 2], [3, 4]] })), throwsCode('NON_FINITE_INPUT'));
  assert.throws(() => decode(JSON.stringify({ ...restored, targetSpace: { ...restored.targetSpace, dimension: 3 } })),
    throwsCode('DIMENSION_MISMATCH'));
  assert.throws(() => decode(JSON.stringify({ ...restored, training: [] })), throwsCode('INVALID_MODEL'));
  const extra = decode(JSON.stringify({ ...restored, unrelatedExtraField: 'not carried to output' }));
  assert.equal(encode(extra), serialized);
  assert.throws(() => project(restored, { ...f.heldout[0]!.source, spaceId: f.targetSpace.id }), throwsCode('SPACE_MISMATCH'));
});

test('heldout cannot leak through families, identities or source IDs with changed revisions', () => {
  const f = positive(), { model } = fitted(f), train = f.anchors[0]!, held = f.heldout[0]!;
  const check = (replacement: Anchor, code: MigrationFailureCode) => {
    assert.throws(() => evaluate(model, [replacement, ...f.heldout.slice(1)], options(f.targetSpace)), throwsCode(code));
  };
  check({ ...held, familyId: train.familyId }, 'FAMILY_LEAKAGE');
  check({ ...held, source: { ...held.source, identity: train.source.identity },
    target: { ...held.target, identity: train.target.identity } }, 'IDENTITY_LEAKAGE');
  for (const revision of [train.source.sourceRef.revision, train.source.sourceRef.revision + 1]) {
    const ref = { id: train.source.sourceRef.id, revision };
    check({ ...held, source: { ...held.source, sourceRef: ref }, target: { ...held.target, sourceRef: ref } }, 'SOURCE_LEAKAGE');
  }
  assert.throws(() => evaluate(model, [held, { ...held, familyId: 'different-held-family' }], options(f.targetSpace)),
    throwsCode('DUPLICATE_ANCHOR'));
  const restored = decode(encode(model));
  assert.throws(() => evaluate(restored, [{ ...held, familyId: train.familyId }, ...f.heldout.slice(1)], options(f.targetSpace)),
    throwsCode('FAMILY_LEAKAGE'));
});

test('zero-cosine ties use stable gallery identities and exclude self', () => {
  const f = positive(), { model } = fitted(f);
  const zero = { ...model, weights: [[0, 0], [0, 0]], targetMean: [0, 0] };
  const held = [[0, 0], [1, 0], [0, 1]].map((y, i) => paired('ties/held', i, [0, 1], y, f.sourceSpace, f.targetSpace));
  const report = evaluate(zero, held, options(f.targetSpace));
  assert.equal(report.metrics.learned.cosineNeighborTopKOverlap, 1);
  close(report.metrics.UNMAPPED.cosineNeighborTopKOverlap, 1 / 3);
  assert.deepEqual(evaluate(zero, [...held].reverse(), options(f.targetSpace)), report);
});

test('readout/seed/k are explicit; seed changes only the random control', () => {
  const f = positive(), { model } = fitted(f), opts = options(f.targetSpace), serialized = encode(model);
  for (const neighborK of [0, f.heldout.length, 1.5]) {
    assert.throws(() => evaluate(model, f.heldout, { ...opts, neighborK }), throwsCode('INVALID_EVALUATION'));
  }
  for (const randomSeed of [-1, 0x100000000, 0.5, NaN]) {
    assert.throws(() => evaluate(model, f.heldout, { ...opts, randomSeed }), throwsCode('INVALID_EVALUATION'));
  }
  assert.throws(() => evaluate(model, f.heldout, { ...opts,
    taskReadout: { ...opts.taskReadout, targetSpaceId: 'wrong-space' } }), throwsCode('SPACE_MISMATCH'));
  assert.throws(() => evaluate(model, f.heldout, { ...opts,
    taskReadout: { ...opts.taskReadout, weights: [[1, 2]] } }), throwsCode('DIMENSION_MISMATCH'));
  assert.throws(() => evaluate(model, f.heldout, { ...opts,
    taskReadout: { ...opts.taskReadout, weights: [[0, 0], [0, 0]] } }), throwsCode('INVALID_EVALUATION'));
  const a = evaluate(model, f.heldout, { ...opts, randomSeed: 0 });
  const b = evaluate(model, f.heldout, { ...opts, randomSeed: 1 });
  assert.deepEqual(a.metrics.learned, b.metrics.learned);
  assert.deepEqual(a.metrics.UNMAPPED, b.metrics.UNMAPPED);
  assert.notDeepEqual(a.metrics.SEEDED_RANDOM, b.metrics.SEEDED_RANDOM);
  assert.deepEqual(evaluate(model, f.heldout, { ...opts, randomSeed: 0 }), a);
  assert.equal(encode(model), serialized);
});
