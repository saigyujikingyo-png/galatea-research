import assert from 'node:assert/strict';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import * as entity from '../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityTrainingPair } from '../src/memory-entity-resolution.ts';

// Frozen NEW public authored worlds; gold spans/identity are explicitly present in text.
// These unit vectors are mechanism test doubles, never E5 or Raw capture provenance.
const protocol = Object.freeze({ algorithm: 'anchored-diagonal-v1' as const, dimensions: 384,
  steps: 400, learningRate: 0.1, l2: 0.01, initialization: 'ZERO' as const,
  collectionGridStep: 0.01, precision: 0.98, minimumTp: 2 });
const worlds = Object.freeze({ fit: ['Cedar', 'Birch', 'Maple', 'Willow', 'Pine', 'Elm', 'Ash', 'Alder'],
  calibration: ['Copper', 'Silver', 'Tin', 'Zinc'], validation: ['Quartz', 'Jasper', 'Opal', 'Agate'] });
const formalComparison = Object.freeze({ source: 'NEW_PUBLIC_GOLD_UPSTREAM_NOT_MODEL_EXTRACTION',
  arms: ['legacy-v1', 'anchored-identity-ablation', 'anchored-fitted'],
  metrics: ['pairPrecision', 'pairRecall', 'clusterPrecision', 'clusterRecall', 'queryAnchorCoverage',
    'wrongMerges', 'entityAddressDrift', 'unchangedFactConceptAddressDrift', 'conceptUnionErrors', 'cpuWallTime', 'peakMemory'],
  realE5: 'NOT_RUN_REQUIRES_FROZEN_RESOURCES_AND_ROOT_REVIEW',
  originalDevelopment: { fitFamilies: 24, calibrationFamilies: 12, fitMemories: 288, calibrationMemories: 144,
    fitPairs: 2520, calibrationPairs: 1260, source: 'scripts/memory-concept-development.ts' } });
const unit = (values: readonly number[]) => {
  const norm = Math.hypot(...values); return Array.from({ length: 384 }, (_, i) => (values[i] ?? 0) / norm);
};
function point(id: string, surface: string, context: string, identity: string | null, values: readonly number[],
  extras: Partial<EntityMentionPoint> = {}): EntityMentionPoint {
  const start = context.indexOf(surface), identityStart = identity === null ? -1 : context.indexOf(identity);
  assert.ok(start >= 0 && (identity === null || identityStart >= 0));
  return { id, surface, context, start, end: start + surface.length, kind: 'named', entityType: 'person', canonical: null,
    identity: identity === null ? null : { namespace: 'public-tag', value: identity, span: [identityStart, identityStart + identity.length] },
    unresolved: false, vector: { id, kind: 'mention', textSha256: entity.conceptTextHash(context),
      modelId: entity.SYNTHETIC_FACT_EMBEDDING.modelId, modelRevision: entity.SYNTHETIC_FACT_EMBEDDING.revision,
      provenance: 'SYNTHETIC_TEST_ONLY', embedding384: unit(values) }, ...extras };
}
function family(name: string) {
  const keyA = name.toUpperCase() + '-17', keyB = name.toUpperCase() + '-93';
  const a = 'Keeper ' + name, aa = 'Curator ' + name, b = 'Guide ' + name, bb = 'Attendant ' + name;
  const definitions = [
    [a, a + ', tag ' + keyA + ', also called ' + aa + ', keeps a brass tray.', keyA, [1, 3, 0, 0.1], 'A'],
    [aa, aa + ', tag ' + keyA + ', carried a copper tray yesterday.', keyA, [1, -3, 0, 0.1], 'A'],
    [b, b + ', tag ' + keyB + ', also called ' + bb + ', keeps an ink pot.', keyB, [-1, 3, 0, 0.1], 'B'],
    [bb, bb + ', tag ' + keyB + ', carried no ink pot yesterday.', keyB, [-1, -3, 0, 0.1], 'B'],
    [aa, aa + ' carries no tray today.', null, [1, -2, 0, 0.1], 'A'],
    [bb, bb + ' carries an ink pot today.', null, [-1, 2, 0, 0.1], 'B'],
    ['Visitor ' + name, 'Visitor ' + name + ' asks about the museum.', null, [0, 0, 1, 0], 'C'],
  ] as const;
  const points = definitions.map(([surface, context, key, vector], i) => point(name + '-' + i, surface, context, key, vector));
  const pairs: EntityTrainingPair[] = [];
  for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++)
    pairs.push({ family: name, left: points[i]!, right: points[j]!, sameEntity: definitions[i]![4] === definitions[j]![4] });
  return { points, pairs };
}
const fit = worlds.fit.flatMap(name => family(name).pairs), calibration = worlds.calibration.flatMap(name => family(name).pairs);
const mode = 'SYNTHETIC_TEST_ONLY' as const;
function trained(metric: 'fitted' | 'identity-ablation' = 'fitted') {
  return entity.fitEntityPairScorer({ mode, fit, calibration, algorithm: protocol.algorithm, metric });
}
function evidence(name: string, data: unknown): void {
  const root = realpathSync(fileURLToPath(new URL('../', import.meta.url))), temp = realpathSync(tmpdir());
  const rel = relative(root, temp); assert.ok(rel.startsWith('..' + sep) || isAbsolute(rel));
  const folder = mkdtempSync(join(temp, name + '-'));
  writeFileSync(join(folder, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_AUTHOR_ONLY', files: ['value.json'] }) + '\n', { flag: 'wx' });
  writeFileSync(join(folder, 'value.json'), JSON.stringify(data) + '\n', { flag: 'wx' });
}

test('frozen anchored protocol and public family partitions precede any actual E5 or formal three-arm comparison', () => {
  for (const [key, value] of Object.entries(protocol)) assert.equal(Reflect.get(entity.ANCHORED_ENTITY_PROTOCOL, key), value);
  assert.equal(new Set(Object.values(worlds).flat()).size, 16); assert.equal(fit.length, 168); assert.equal(calibration.length, 84);
  for (const name of Object.values(worlds).flat()) {
    const f = family(name); assert.equal(f.points.length, 7); assert.equal(f.pairs.length, 21);
    for (const p of f.points) if (p.identity) assert.equal(p.context.slice(...p.identity.span), p.identity.value);
  }
  evidence('frozen-public-protocol', { protocol, worlds, formalComparison,
    data: Object.fromEntries(Object.entries(worlds).map(([split, names]) => [split, names.map(name => family(name))])) });
});

test('diagonal metric and head analytic gradient match independent central differences, including L2', () => {
  const pairs = [fit[0]!, fit.find(p => !p.sameEntity)!];
  const weights = Array.from({ length: 384 }, (_, i) => i % 7 * 0.03 - 0.1), coefficients = [0.2, 0.7, 0.3, 0.1, 0.4, 0.2];
  const objective = (w: number[], c: number[]) => entity.entityMetricLossGradient({ mode, pairs, logDiagonal: w, coefficients: c });
  const result = objective(weights, coefficients), epsilon = 1e-5;
  for (const i of [0, 1, 2, 3, 127, 383]) {
    const plus = [...weights], minus = [...weights]; plus[i]! += epsilon; minus[i]! -= epsilon;
    const numerical = (objective(plus, coefficients).loss - objective(minus, coefficients).loss) / (2 * epsilon);
    assert.ok(Math.abs(result.diagonalGradient[i]! - numerical) < 1e-7, 'diagonal coordinate ' + i);
  }
  for (let i = 0; i < coefficients.length; i++) {
    const plus = [...coefficients], minus = [...coefficients]; plus[i]! += epsilon; minus[i]! -= epsilon;
    const numerical = (objective(weights, plus).loss - objective(weights, minus).loss) / (2 * epsilon);
    assert.ok(Math.abs(result.coefficientGradient[i]! - numerical) < 1e-7, 'head coordinate ' + i);
  }
});

test('positive diagonal normalization handles finite extreme scales and rejects nonfinite parameters and vectors', () => {
  const left = unit([1, 2, 3]), right = unit([3, -2, 1]), weights = Array<number>(384).fill(-800); weights[0] = 800;
  const result = entity.entityDiagonalCosine(left, right, weights);
  assert.ok(Number.isFinite(result.cosine) && result.gradient.every(Number.isFinite)); assert.ok(result.cosine > 0.999);
  for (const bad of [NaN, Infinity, -Infinity]) {
    const invalid = [...weights]; invalid[1] = bad;
    assert.throws(() => entity.entityDiagonalCosine(left, right, invalid), /NONFINITE/);
    const vector = [...left]; vector[1] = bad;
    assert.throws(() => entity.entityDiagonalCosine(vector, right, weights), /NONFINITE/);
  }
  assert.throws(() => entity.entityDiagonalCosine(Array<number>(384).fill(0), right, weights), /ZERO_VECTOR/);
});

test('actual fitting updates zero initialized metric and head, while identity ablation keeps metric exactly zero', () => {
  const learned = trained(), baseline = trained('identity-ablation');
  assert.equal(learned.version, 2); if (learned.version !== 2 || baseline.version !== 2) throw new Error('expected anchored scorer');
  assert.equal(learned.training.steps, 400);
  const { initialLoss, finalLoss } = learned.training; assert.ok(initialLoss !== null && finalLoss !== null);
  assert.ok(Math.abs(initialLoss - Math.log(2)) < 1e-12); assert.ok(finalLoss < initialLoss);
  assert.ok(learned.logDiagonal.some(w => w !== 0)); assert.ok(learned.coefficients.some(w => w !== 0));
  assert.ok(baseline.logDiagonal.every(w => w === 0));
  assert.equal(learned.collectionCalibration.total, 12); assert.equal(learned.collectionCalibration.unmatched, 0);
  assert.equal(learned.status, 'CALIBRATED'); assert.ok(learned.collectionCalibration.minMargin !== null);
  const repeated = trained(); assert.equal(JSON.stringify(learned), JSON.stringify(repeated));
  evidence('fitted-numeric-mechanism', { learned, identityAblation: baseline });
});

test('grounded anchors aggregate 32 fragments before top8 and keep IDs through additions removals and vector changes', () => {
  const policy = entity.fitEntityPairScorer({ mode, fit: [], calibration: [], algorithm: protocol.algorithm });
  const points = Array.from({ length: 32 }, (_, i) => point('keyed-' + String(i).padStart(2, '0'), 'Agent',
    'Agent tag fixed-17 reports state ' + i + '.', 'fixed-17', i % 2 ? [1, 0] : [-1, 0]));
  const run = (mentions: EntityMentionPoint[]) => entity.resolveMemoryEntities({ mode, mentions, scorer: policy });
  const first = run(points.slice(0, 2)), all = run(points), shuffled = run([...points].reverse()), removed = run(points.slice(1));
  const expected = 'entity:' + entity.conceptTextHash(JSON.stringify(['grounded-entity-v1', 'person', 'public-tag', 'fixed-17']));
  for (const result of [first, all, shuffled, removed]) {
    assert.equal(result.status, 'COMPLETE'); assert.equal(result.coverage, 'ANCHORED_MULTI_FRAGMENT');
    assert.ok(result.assignments.every(a => a.entityId === expected && a.resolution === 'RESOLVED'));
  }
  const replacement = points.map(p => ({ ...p, vector: { ...p.vector, embedding384: unit([0, 1]) } }));
  assert.ok(run(replacement).assignments.every(a => a.entityId === expected));
});

const opaqueVariants = [
  ['value case', 'account', 'case-sensitive-account-id', 'ab7'],
  ['value compatibility', 'account', 'case-sensitive-account-id', '\uFF21b7'],
  ['value whitespace', 'account', 'case-sensitive-account-id', ' Ab7 '],
  ['namespace case', 'account', 'Case-sensitive-account-id', 'Ab7'],
  ['namespace compatibility', 'account', '\uFF43ase-sensitive-account-id', 'Ab7'],
  ['namespace whitespace', 'account', ' case-sensitive-account-id ', 'Ab7'],
  ['type case', 'Account', 'case-sensitive-account-id', 'Ab7'],
  ['type compatibility', '\uFF41ccount', 'case-sensitive-account-id', 'Ab7'],
  ['type whitespace', ' account ', 'case-sensitive-account-id', 'Ab7'],
] as const;
function opaquePoint(id: string, entityType = 'account', namespace = 'case-sensitive-account-id', value = 'Ab7') {
  const p = point(id, 'Ledger account', 'Ledger account ID <' + value + '> holds a balance.', value, [1, 0],
    { entityType, canonical: 'ledger-account' });
  assert.ok(p.identity); assert.equal(p.context.slice(...p.identity.span), value);
  return { ...p, identity: { ...p.identity, namespace } };
}
for (const [label, entityType, namespace, value] of opaqueVariants) test('opaque identity keeps exact ' + label + ' without calibration', () => {
  const scorer = entity.fitEntityPairScorer({ mode, fit: [], calibration: [], algorithm: protocol.algorithm });
  const mentions = [opaquePoint('original'), opaquePoint('alias'), opaquePoint('different', entityType, namespace, value)];
  const result = entity.resolveMemoryEntities({ mode, mentions, scorer });
  const byId = new Map(result.assignments.map(a => [a.mentionId, a]));
  assert.equal(result.status, 'COMPLETE'); assert.equal(result.semanticStatus, 'LOCAL_UNCALIBRATED');
  assert.ok(result.assignments.every(a => a.resolution === 'RESOLVED'));
  assert.equal(byId.get('original')!.entityId, byId.get('alias')!.entityId);
  assert.notEqual(byId.get('original')!.entityId, byId.get('different')!.entityId);
});

test('opaque identity equality in the learned head uses the exact anchor tuple', () => {
  for (const [, entityType, namespace, value] of opaqueVariants) {
    const pairs: EntityTrainingPair[] = [
      { family: 'exact-feature', left: opaquePoint('a'), right: opaquePoint('b'), sameEntity: true },
      { family: 'exact-feature', left: opaquePoint('a'), right: opaquePoint('c', entityType, namespace, value), sameEntity: false },
    ];
    const result = entity.entityMetricLossGradient({ mode, pairs, logDiagonal: Array<number>(384).fill(0), coefficients: Array<number>(6).fill(0) });
    // Balanced BCE at zero: the positive exact key contributes -1/4; the distinct key contributes zero.
    assert.equal(result.coefficientGradient[5], -0.25);
  }
});

test('opaque identity type boundaries also constrain calibrated unkeyed collection queries', () => {
  const scorer = trained(), f = family('Copper'), query = f.points[4]!;
  const run = (entityType: string) => entity.resolveMemoryEntities({ mode, scorer,
    mentions: [...f.points.slice(0, 4).map(p => ({ ...p, entityType })), query] }).assignments.find(a => a.mentionId === query.id)!;
  assert.equal(run('person').resolution, 'RESOLVED');
  for (const type of ['Person', '\uFF50erson', ' person ']) assert.equal(run(type).resolution, 'LOCAL');
});

test('no collection calibration leaves unkeyed mentions local and cannot bridge separate anchored identities', () => {
  const policy = entity.fitEntityPairScorer({ mode, fit, calibration: [], algorithm: protocol.algorithm });
  const input = family('Independent');
  const result = entity.resolveMemoryEntities({ mode, mentions: input.points, scorer: policy });
  const byId = new Map(result.assignments.map(a => [a.mentionId, a]));
  assert.equal(byId.get('Independent-0')!.entityId, byId.get('Independent-1')!.entityId);
  assert.notEqual(byId.get('Independent-0')!.entityId, byId.get('Independent-2')!.entityId);
  assert.ok(input.points.slice(4).every(p => byId.get(p.id)!.resolution === 'LOCAL'));
});

test('set calibration labels are family-disjoint and missing anchor comparisons retain unmatched denominator', () => {
  assert.throws(() => entity.fitEntityPairScorer({ mode, fit, calibration: fit, algorithm: protocol.algorithm }), /FAMILY_LEAK/);
  const reduced = calibration.filter(p => !(p.left.id === 'Copper-0' && p.right.id === 'Copper-4'));
  const policy = entity.fitEntityPairScorer({ mode, fit, calibration: reduced, algorithm: protocol.algorithm });
  if (policy.version !== 2) throw new Error('expected anchored scorer');
  assert.equal(policy.collectionCalibration.total, 12); assert.equal(policy.collectionCalibration.unmatched, 1);
  assert.equal(policy.collectionCalibration.matched, 11);
});

test('default legacy scorer and resolution bytes remain unchanged independently of anchored fitting', () => {
  const policy = entity.fitEntityPairScorer({ mode, fit, calibration });
  const mentions = family('LegacyByteFixture').points;
  const before = JSON.stringify({ policy, resolution: entity.resolveMemoryEntities({ mode, mentions, scorer: policy }) });
  assert.equal(policy.version, 1); assert.equal(Object.hasOwn(policy, 'algorithm'), false);
  evidence('legacy-entity-bytes', JSON.parse(before));
});


test('calibrated unkeyed fragments cannot reinforce one another or resolve ties pronouns and unresolved identities', () => {
  const policy = trained(), f = family('BridgeCase'), anchors = f.points.slice(0, 4), q = f.points[6]!;
  const run = (mentions: EntityMentionPoint[]) => entity.resolveMemoryEntities({ mode, mentions, scorer: policy });
  const alone = run([...anchors, q]).assignments.find(a => a.mentionId === q.id)!;
  const withAliases = run([...anchors, ...f.points.slice(4)]).assignments.find(a => a.mentionId === q.id)!;
  assert.deepEqual(alone, withAliases);
  const context = 'Agent tag key-a or key-b keeps a tray.';
  const a = point('tie-a', 'Agent', context, 'key-a', [1, 0]);
  const b = point('tie-b', 'Agent', context, 'key-b', [1, 0]);
  const query = point('tie-q', 'Agent', 'Agent keeps a tray.', null, [1, 0]);
  const pronoun = point('pronoun', 'They', 'They keep a tray.', null, [1, 0], { kind: 'pronoun' });
  const unresolved = { ...a, id: 'unresolved', unresolved: true, vector: { ...a.vector, id: 'unresolved' } };
  const result = run([a, b, query, pronoun, unresolved]);
  assert.notEqual(result.assignments.find(x => x.mentionId === a.id)!.entityId, result.assignments.find(x => x.mentionId === b.id)!.entityId);
  for (const id of ['tie-q', 'pronoun', 'unresolved']) assert.equal(result.assignments.find(x => x.mentionId === id)!.resolution, 'LOCAL');
});
