import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMemoryHybridIndex, fitMemoryHybridPolicy, fitMemoryHybridPolicyAcrossPools, rankMemoryHybrid,
  MEMORY_EMBEDDING_SIZE, MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridCandidate, MemoryHybridDevelopmentExample, MemoryHybridFitOptions, MemoryHybridIndex,
  MemoryHybridPooledDevelopmentExample, MemoryHybridQuery, MemoryHybridQuerySignal,
  MemoryHybridV2FitOptions, MemoryHybridV3FitOptions, MemoryHybridPolicyV3 } from '../src/memory-hybrid-retrieval.ts';

// Orthonormal vectors test arithmetic/learning, not multilingual model quality.
function basis(dimension: number): number[] {
  const vector = new Array<number>(MEMORY_EMBEDDING_SIZE).fill(0); vector[dimension] = 1; return vector;
}
const metadata = { recordedAtMs: null, importance: null, sourceReliability: null } as const;
function candidate(id: string, text: string, dimension = 0, language: MemoryHybridCandidate['language'] = 'en'): MemoryHybridCandidate {
  return { ref: { id, revision: 1 }, text, language, embedding: basis(dimension), metadata };
}
function query(text: string, dimension = 0, limit = 5): MemoryHybridQuery {
  return { text, embedding: basis(dimension), limit, asOfMs: 1_000_000 };
}
const options: MemoryHybridFitOptions = {
  epochs: 200, learningRate: 0.1, l2: 0.001, maxNegativesPerQuery: 16,
  minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0,
};
const v2Options: MemoryHybridV2FitOptions = { ...options, version: 2, poolKind: 'native-4' };
const v3Options: MemoryHybridV3FitOptions = { ...options, version: 3, pool: { kind: 'native-4' } };
const two = () => buildMemoryHybridIndex([candidate('red', 'red key', 0), candidate('blue', 'blue key', 1)]);
function development(): MemoryHybridDevelopmentExample[] {
  const example = (familyId: string, partition: 'fit' | 'calibration', text: string, dimension: number, id: string | null): MemoryHybridDevelopmentExample => ({
    familyId, partition, query: query(text, dimension), relevantRefs: id === null ? [] : [{ id, revision: 1 }],
  });
  return [
    example('fit-red', 'fit', 'blue finder', 0, 'red'),
    example('fit-blue', 'fit', 'red finder', 1, 'blue'),
    example('fit-unknown', 'fit', 'unrecorded object', 2, null),
    example('cal-red', 'calibration', 'blue location', 0, 'red'),
    example('cal-blue', 'calibration', 'red location', 1, 'blue'),
    example('cal-unknown', 'calibration', 'missing destination', 2, null),
  ];
}
function fourPool(prefix: string, positives: number, allLexical = false): MemoryHybridIndex {
  return buildMemoryHybridIndex(Array.from({ length: 4 }, (_, i) => candidate(prefix + i,
    i < positives || allLexical ? 'key' : 'shelf', i < positives ? 0 : i + 1)));
}
function pooledExample(index: MemoryHybridIndex, familyId: string, partition: 'fit' | 'calibration',
  relevantIds: readonly string[]): MemoryHybridPooledDevelopmentExample {
  return { index, familyId, partition, query: query('key', 0, 4), relevantRefs: relevantIds.map(id => ({ id, revision: 1 })) };
}

test('BM25 uses term frequency and document length with independently calculated scores', () => {
  const index = buildMemoryHybridIndex([candidate('twice', 'red red key'), candidate('once', 'red blue key')]);
  const result = rankMemoryHybrid(index, query('RED'), { mode: 'lexical' });
  assert.deepEqual(result.hits.map(hit => hit.ref.id), ['twice', 'once']);
  const idf = Math.log(1.2);
  assert.ok(Math.abs(result.hits[0]!.score - idf * 4.4 / 3.2) < 1e-12);
  assert.ok(Math.abs(result.hits[1]!.score - idf) < 1e-12);
  assert.equal(result.calibrated, false);
});

test('CJK word/bigram lexical overlap retrieves subphrases without translating original text', () => {
  const index = buildMemoryHybridIndex([
    candidate('umbrella', '雨伞放在玄关的蓝色盒子里。', 0, 'zh'),
    candidate('keys', '鍵は玄関の青い箱にあります。', 1, 'ja'),
    candidate('cup', '水壶放在厨房。', 2, 'zh'),
  ]);
  assert.equal(rankMemoryHybrid(index, query('雨伞的存放位置'), { mode: 'lexical' }).hits[0]?.ref.id, 'umbrella');
  assert.equal(rankMemoryHybrid(index, query('青い箱にある鍵'), { mode: 'lexical' }).hits[0]?.ref.id, 'keys');
  assert.match(index.tokenizer, /Intl\.Segmenter\(zh,en,ja\)/);
});

test('dense scores use supplied unit vectors and remain independent of lexical overlap', () => {
  const index = buildMemoryHybridIndex([candidate('target', '蓝色收纳盒', 0, 'zh'), candidate('lexical', 'key location', 1)]);
  const result = rankMemoryHybrid(index, query('key location'), { mode: 'dense' });
  assert.equal(result.hits[0]?.ref.id, 'target');
  assert.equal(result.hits[0]?.score, 1);
  assert.equal(result.hits[0]?.lexicalScore, 0);
  assert.equal(result.hits[1]?.score, 0);
});

test('index copies caller vectors and metadata, and stable ties retain original candidate order', () => {
  const original = candidate('first', 'shared', 0), mutable = { ...original, embedding: basis(0), metadata: { ...metadata, recordedAtMs: 0 } };
  const index = buildMemoryHybridIndex([mutable, candidate('second', 'shared', 0)]);
  mutable.embedding.fill(0); mutable.metadata.recordedAtMs = 2_000_000;
  const result = rankMemoryHybrid(index, query('shared', 0, 1), { mode: 'dense' });
  assert.equal(result.hits[0]?.ref.id, 'first');
  assert.equal(result.hits.length, 1);
  assert.ok(Object.isFrozen(result.hits[0]!.ref));
  assert.ok(!Object.hasOwn(result.hits[0]!, 'text'));
});

test('fit changes actual coefficients, lowers loss, and learns against misleading lexical matches', () => {
  const index = two(), fitted = fitMemoryHybridPolicy(index, development(), options);
  assert.equal(fitted.status, 'QUALIFIED');
  assert.ok(fitted.report.coefficientL2Delta > 0);
  assert.ok(fitted.report.finalLoss < fitted.report.initialLoss);
  assert.equal(fitted.report.optimizerSteps, 200);
  assert.equal(fitted.report.fitQueries, 3);
  assert.equal(fitted.report.calibrationQueries, 3);
  assert.deepEqual(fitted.report.metadataAvailable, { recordedAtMs: 0, importance: 0, sourceReliability: 0 });
  const unseen = query('blue whereabouts', 0);
  assert.equal(rankMemoryHybrid(index, unseen, { mode: 'lexical' }).hits[0]?.ref.id, 'blue');
  assert.equal(rankMemoryHybrid(index, unseen, { mode: 'hybrid', policy: fitted.policy }).hits[0]?.ref.id, 'red');
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.dense.status, 'QUALIFIED');
  assert.deepEqual(fitted.policy.calibration.hybrid.counts, { queries: 3, answerable: 2, unanswerable: 1,
    accepted: 2, correctTop: 2, wrongTop: 0, rejectedUnanswerable: 1,
    correctAnswerableCoverage: 1, noAnswerRejection: 1, wrongTopRate: 0 });
});

test('qualified rejection refuses unsupported queries and policy JSON reload preserves ranking', () => {
  const index = two(), fitted = fitMemoryHybridPolicy(index, development(), options);
  const restored = JSON.parse(JSON.stringify(fitted.policy)) as typeof fitted.policy;
  const unknown = rankMemoryHybrid(index, query('never observed', 2), { mode: 'hybrid', policy: restored });
  assert.equal(unknown.status, 'rejected');
  assert.equal(unknown.reason, 'below-threshold');
  assert.equal(unknown.hits.length, 0);
  assert.ok(unknown.ranked.length > 0); // Diagnostic ranking cannot be mistaken for accepted hits.
  assert.deepEqual(rankMemoryHybrid(index, query('red whereabouts', 1), { mode: 'hybrid', policy: restored }),
    rankMemoryHybrid(index, query('red whereabouts', 1), { mode: 'hybrid', policy: fitted.policy }));
});

test('inseparable calibration examples produce NO_QUALIFIED_POLICY instead of always-abstain success', () => {
  const index = two(), examples = development();
  examples[5] = { familyId: 'indistinguishable-negative', partition: 'calibration', query: examples[3]!.query, relevantRefs: [] };
  const fitted = fitMemoryHybridPolicy(index, examples, options);
  assert.equal(fitted.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.hybrid.minimumTopScore, null);
  const result = rankMemoryHybrid(index, query('blue location'), { mode: 'hybrid', policy: fitted.policy });
  assert.equal(result.reason, 'policy-not-qualified');
  assert.equal(result.calibrated, false);
  assert.equal(result.hits.length, 0);
});

test('calibration labels cannot alter fitted coefficients and families cannot span partitions', () => {
  const index = two(), examples = development(), fitted = fitMemoryHybridPolicy(index, examples, options);
  const changed = examples.map(example => example.partition === 'calibration' && example.relevantRefs.length
    ? { ...example, relevantRefs: [{ id: example.relevantRefs[0]!.id === 'red' ? 'blue' : 'red', revision: 1 }] } : example);
  assert.deepEqual(fitMemoryHybridPolicy(index, changed, options).policy.coefficients, fitted.policy.coefficients);
  examples[3] = { ...examples[3]!, familyId: examples[0]!.familyId };
  assert.throws(() => fitMemoryHybridPolicy(index, examples, options), /FAMILY_LEAKAGE/);
});

test('available metadata is a declared feature and future timestamps are rejected', () => {
  const index = buildMemoryHybridIndex([{ ...candidate('recent', 'key', 0), metadata: {
    recordedAtMs: 500, importance: 0.8, sourceReliability: 0.7 } }]);
  assert.equal(rankMemoryHybrid(index, { ...query('key'), asOfMs: 500 }, { mode: 'dense' }).hits[0]?.ref.id, 'recent');
  assert.throws(() => rankMemoryHybrid(index, { ...query('key'), asOfMs: 499 }, { mode: 'dense' }), /FUTURE_RECORD/);
});

test('empty pools and lexical misses remain empty; invalid vectors and policies never yield scores', () => {
  assert.equal(rankMemoryHybrid(buildMemoryHybridIndex([]), query('key'), { mode: 'dense' }).reason, 'empty-index');
  assert.equal(rankMemoryHybrid(two(), query('absent'), { mode: 'lexical' }).reason, 'no-lexical-match');
  assert.throws(() => buildMemoryHybridIndex([{ ...candidate('bad', 'key'), embedding: [1] }]), /EMBEDDING_SIZE/);
  assert.throws(() => buildMemoryHybridIndex([{ ...candidate('bad', 'key'), embedding: new Array(384).fill(0) }]), /EMBEDDING_UNIT_NORM/);
  const nonfinite = basis(0); nonfinite[3] = NaN;
  assert.throws(() => rankMemoryHybrid(two(), { ...query('key'), embedding: nonfinite }, { mode: 'dense' }), /EMBEDDING_FINITE/);
  assert.throws(() => rankMemoryHybrid(two(), query('key'), { mode: 'hybrid' }), /POLICY_REQUIRED/);
  const fitted = fitMemoryHybridPolicy(two(), development(), options);
  assert.throws(() => rankMemoryHybrid(two(), query('key'), { mode: 'hybrid', policy: {
    ...fitted.policy, coefficients: [NaN, ...fitted.policy.coefficients.slice(1)] } }), /POLICY/);
  assert.throws(() => fitMemoryHybridPolicy(two(), development().map(example => ({ ...example,
    relevantRefs: [{ id: 'not-in-this-pool', revision: 1 }] })), options), /OUTSIDE_POOL/);
});

test('the original fit API and explicit repeated single-pool API return identical numerical results', () => {
  const index = buildMemoryHybridIndex([
    { ...candidate('red', 'red key', 0), metadata: { ...metadata, recordedAtMs: 100, importance: 0.5 } },
    { ...candidate('blue', 'blue key', 1), metadata: { ...metadata, recordedAtMs: 200 } },
  ]), examples = development();
  const original = fitMemoryHybridPolicy(index, examples, options);
  const pooled = fitMemoryHybridPolicyAcrossPools(examples.map(example => ({ ...example, index })), options);
  assert.deepEqual(pooled, original);
  assert.deepEqual(pooled.report.metadataAvailable, { recordedAtMs: 2, importance: 1, sourceReliability: 0 });
  assert.deepEqual(rankMemoryHybrid(index, query('blue whereabouts'), { mode: 'hybrid', policy: pooled.policy }),
    rankMemoryHybrid(index, query('blue whereabouts'), { mode: 'hybrid', policy: original.policy }));
});

test('identical queries use their own four-ref BM25 statistics during both fitting and calibration', () => {
  const fitPositive = fourPool('fp', 1), fitNegative = fourPool('fn', 0, true);
  const calPositive = fourPool('cp', 1), calNegative = fourPool('cn', 0, true);
  const examples = [pooledExample(fitPositive, 'fit-positive', 'fit', ['fp0']),
    pooledExample(fitNegative, 'fit-negative', 'fit', []),
    pooledExample(calPositive, 'cal-positive', 'calibration', ['cp0']),
    pooledExample(calNegative, 'cal-negative', 'calibration', [])];
  const fitted = fitMemoryHybridPolicyAcrossPools(examples, options);
  // N=4, equal one-token documents: df=1 in the positive pool and df=4 in the negative pool.
  // Query-balanced training gives the sole positive weight .25, its three negatives total .25,
  // and the all-negative query weight .5. This cannot be reproduced by a merged global index.
  const sparseBm25 = Math.log(10 / 3), crowdedBm25 = Math.log(10 / 9);
  const expectedCenter = 0.25 * Math.log1p(sparseBm25) + 0.5 * Math.log1p(crowdedBm25);
  assert.ok(Math.abs(fitted.policy.centers[0]! - expectedCenter) < 1e-12);
  assert.equal(fitted.report.fitPairs, 8);
  assert.equal(fitted.status, 'QUALIFIED');
  const accepted = rankMemoryHybrid(calPositive, examples[2]!.query, { mode: 'hybrid', policy: fitted.policy });
  const rejected = rankMemoryHybrid(calNegative, examples[3]!.query, { mode: 'hybrid', policy: fitted.policy });
  assert.equal(accepted.hits[0]?.ref.id, 'cp0');
  assert.ok(Math.abs(accepted.ranked[0]!.lexicalScore - sparseBm25) < 1e-12);
  assert.equal(rejected.reason, 'below-threshold'); assert.deepEqual(rejected.hits, []);
  assert.ok(rejected.ranked.every(hit => hit.ref.id.startsWith('cn')));
  assert.ok(Math.abs(rejected.ranked[0]!.lexicalScore - crowdedBm25) < 1e-12);
  assert.equal(fitted.policy.calibration.dense.counts?.correctTop, 1);
  assert.equal(fitted.policy.calibration.dense.counts?.rejectedUnanswerable, 1);
  assert.equal(fitted.policy.calibration.lexical.counts?.correctTop, 1);
});

test('the same query can have two supporting refs in one four-ref pool and none in another', () => {
  const fitPositive = fourPool('fp', 2, true), fitNegative = fourPool('fn', 0, true);
  const calPositive = fourPool('cp', 2, true), calNegative = fourPool('cn', 0, true);
  const examples = [pooledExample(fitPositive, 'fit-two', 'fit', ['fp0', 'fp1']),
    pooledExample(fitNegative, 'fit-none', 'fit', []),
    pooledExample(calPositive, 'cal-two', 'calibration', ['cp0', 'cp1']),
    pooledExample(calNegative, 'cal-none', 'calibration', [])];
  const fitted = fitMemoryHybridPolicyAcrossPools(examples, options);
  assert.equal(fitted.status, 'QUALIFIED');
  const positive = rankMemoryHybrid(calPositive, examples[2]!.query, { mode: 'hybrid', policy: fitted.policy });
  assert.deepEqual(positive.hits.map(hit => hit.ref.id), ['cp0', 'cp1']);
  assert.equal(positive.scoreGap, 0, 'two equally supported refs need not have a positive runner-up margin');
  assert.deepEqual(rankMemoryHybrid(calNegative, examples[3]!.query, { mode: 'hybrid', policy: fitted.policy }).hits, []);
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.dense.status, 'QUALIFIED');
});

test('a locally indistinguishable no-answer pool prevents qualification instead of borrowing another pool gap', () => {
  const fitPositive = fourPool('fp', 1), fitNegative = fourPool('fn', 0, true);
  const calPositive = fourPool('cp', 1), adversarial = fourPool('adversary', 1);
  const fitted = fitMemoryHybridPolicyAcrossPools([
    pooledExample(fitPositive, 'fit-positive', 'fit', ['fp0']), pooledExample(fitNegative, 'fit-negative', 'fit', []),
    pooledExample(calPositive, 'cal-positive', 'calibration', ['cp0']),
    pooledExample(adversarial, 'cal-adversarial-unknown', 'calibration', []),
  ], options);
  for (const mode of ['lexical', 'dense', 'hybrid'] as const) {
    assert.equal(fitted.policy.calibration[mode].status, 'NO_QUALIFIED_POLICY');
    assert.equal(rankMemoryHybrid(adversarial, query('key', 0, 4), { mode, policy: fitted.policy }).reason, 'policy-not-qualified');
  }
});

test('pooled supervision cannot name another pool ref or split one family across fit and calibration', () => {
  const positive = fourPool('p', 1), negative = fourPool('n', 0, true);
  const examples = [pooledExample(positive, 'fit-positive', 'fit', ['p0']), pooledExample(negative, 'fit-negative', 'fit', []),
    pooledExample(positive, 'cal-positive', 'calibration', ['p0']), pooledExample(negative, 'cal-negative', 'calibration', [])];
  const outside = examples.map((example, index) => index === 3 ? { ...example, relevantRefs: [{ id: 'p0', revision: 1 }] } : example);
  assert.throws(() => fitMemoryHybridPolicyAcrossPools(outside, options), /DEVELOPMENT_REF_OUTSIDE_POOL/);
  const crossed = examples.map((example, index) => index === 3 ? { ...example, familyId: 'fit-positive' } : example);
  assert.throws(() => fitMemoryHybridPolicyAcrossPools(crossed, options), /FAMILY_LEAKAGE/);
  const fabricated = examples.map((example, index) => index === 3 ? { ...example, index: { ...negative } } : example);
  assert.throws(() => fitMemoryHybridPolicyAcrossPools(fabricated, options), /MEMORY_HYBRID_INDEX/);
  const fitted = fitMemoryHybridPolicyAcrossPools(examples, options);
  assert.equal(fitted.report.fitFamilies, 2); assert.equal(fitted.report.calibrationFamilies, 2);
});

function signal(id: string, values: Partial<Omit<MemoryHybridQuerySignal, 'ref'>> = {}): MemoryHybridQuerySignal {
  return { ref: { id, revision: 1 }, conceptAssociation: null, conflictSupport: null,
    multimodalScore: null, coverage: null, disagreement: null, ...values };
}

test('v2 preserves all v1 numerical parameters when query signals are missing and requires explicit selection', () => {
  const index = two(), v1 = fitMemoryHybridPolicy(index, development(), options);
  const v2 = fitMemoryHybridPolicy(index, development(), v2Options);
  assert.equal(v1.policy.version, 1); assert.equal(v1.policy.coefficients.length, 10);
  assert.equal(v2.policy.version, 2); assert.equal(v2.policy.coefficients.length, 20);
  assert.equal(v2.policy.centers.length, 19);
  assert.deepEqual(v2.policy.coefficients.slice(0, 10), v1.policy.coefficients);
  assert.deepEqual(v2.policy.coefficients.slice(10), Array<number>(10).fill(0));
  assert.deepEqual(v2.policy.centers.slice(0, 9), v1.policy.centers);
  assert.deepEqual(v2.policy.scales.slice(0, 9), v1.policy.scales);
  assert.deepEqual(v2.policy.calibration, v1.policy.calibration);
  for (const mode of ['lexical', 'dense', 'hybrid'] as const)
    assert.deepEqual(rankMemoryHybrid(index, query('blue whereabouts'), { mode, policy: v1.policy }),
      rankMemoryHybrid(index, query('blue whereabouts'), { mode, policy: v2.policy, version: 2, poolKind: 'native-4' }));
  assert.throws(() => rankMemoryHybrid(index, { ...query('blue'), signals: [] }, { mode: 'dense' }), /SIGNALS_REQUIRE_V2/);
  assert.throws(() => fitMemoryHybridPolicy(index, development().map(row => ({ ...row,
    query: { ...row.query, signals: [] } })), options), /SIGNALS_REQUIRE_V2/);
  // Invalid persisted-policy mixes are intentionally supplied through the untyped call boundary.
  assert.throws(() => Reflect.apply(rankMemoryHybrid, undefined, [index, query('blue'),
    { mode: 'hybrid', policy: v2.policy }]), /POLICY/);
  assert.throws(() => Reflect.apply(rankMemoryHybrid, undefined, [index, query('blue'),
    { mode: 'hybrid', policy: v1.policy, version: 2, poolKind: 'native-4' }]), /POLICY/);
});

test('all five v2 signal values are learned jointly and held-apart rejection defeats identical base rankings', () => {
  const index = buildMemoryHybridIndex([candidate('a', 'shared'), candidate('b', 'shared')]);
  const fields = ['conceptAssociation', 'conflictSupport', 'multimodalScore', 'coverage', 'disagreement'] as const;
  const examples: MemoryHybridDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) for (const field of fields) for (const target of ['a', 'b', null]) {
    const good = field === 'conflictSupport' || field === 'disagreement' ? 0 : 1, bad = 1 - good;
    examples.push({ familyId: partition + '-' + field + '-' + target, partition,
      query: { ...query('shared'), signals: ['a', 'b'].map(id => signal(id, { [field]: id === target ? good : bad })) },
      relevantRefs: target === null ? [] : [{ id: target, revision: 1 }] });
  }
  const fitted = fitMemoryHybridPolicy(index, examples, v2Options);
  assert.equal(fitted.status, 'QUALIFIED'); assert.ok(fitted.report.finalLoss < fitted.report.initialLoss);
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.dense.status, 'NO_QUALIFIED_POLICY');
  for (const field of fields) {
    const coefficient = fitted.policy.coefficients[fitted.report.features.indexOf(field) + 1]!;
    assert.ok(field === 'conflictSupport' || field === 'disagreement' ? coefficient < 0 : coefficient > 0);
  }
  for (const row of examples.filter(example => example.partition === 'calibration')) {
    const result = rankMemoryHybrid(index, row.query, { mode: 'hybrid', policy: fitted.policy, version: 2, poolKind: 'native-4' });
    assert.deepEqual(result.hits.map(hit => hit.ref), row.relevantRefs);
  }
  const changed = examples.map(row => row.partition === 'calibration' && row.relevantRefs.length ? {
    ...row, relevantRefs: [{ id: row.relevantRefs[0]!.id === 'a' ? 'b' : 'a', revision: 1 }],
  } : row);
  assert.deepEqual(fitMemoryHybridPolicy(index, changed, v2Options).policy.coefficients, fitted.policy.coefficients);
});

test('v2 learns observed zero separately from missing and keeps single-pool and across-pool APIs identical', () => {
  const index = buildMemoryHybridIndex([candidate('a', 'shared'), candidate('b', 'shared')]);
  const examples: MemoryHybridDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) for (const target of ['a', 'b', null])
    examples.push({ familyId: partition + '-known-zero-' + target, partition,
      query: { ...query('shared'), signals: ['a', 'b'].map(id => signal(id, { multimodalScore: id === target ? 0 : null })) },
      relevantRefs: target === null ? [] : [{ id: target, revision: 1 }] });
  const fitted = fitMemoryHybridPolicy(index, examples, v2Options);
  assert.equal(fitted.status, 'QUALIFIED');
  const valueIndex = fitted.report.features.indexOf('multimodalScore'), knownIndex = fitted.report.features.indexOf('multimodalScoreKnown');
  assert.equal(fitted.policy.coefficients[valueIndex + 1], 0);
  assert.ok(fitted.policy.coefficients[knownIndex + 1]! > 0);
  assert.deepEqual(fitMemoryHybridPolicyAcrossPools(examples.map(row => ({ ...row, index })), v2Options), fitted);
  const policy = JSON.parse(JSON.stringify(fitted.policy)) as typeof fitted.policy;
  assert.equal(rankMemoryHybrid(index, examples[4]!.query, { mode: 'hybrid', policy, version: 2, poolKind: 'native-4' }).hits[0]!.ref.id, 'b');
  assert.equal(rankMemoryHybrid(index, examples[5]!.query, { mode: 'hybrid', policy, version: 2, poolKind: 'native-4' }).status, 'rejected');
});

test('v2 rejects foreign or stale signal refs and separates pool kinds without losing empty-pool behavior', () => {
  const index = two(), fitted = fitMemoryHybridPolicy(index, development(), v2Options);
  const run = (signals: readonly MemoryHybridQuerySignal[]) => rankMemoryHybrid(index, { ...query('key'), signals },
    { mode: 'hybrid', policy: fitted.policy, version: 2, poolKind: 'native-4' });
  assert.throws(() => run([signal('foreign')]), /SIGNAL_REF_OUTSIDE_POOL/);
  assert.throws(() => run([{ ...signal('red'), ref: { id: 'red', revision: 2 } }]), /SIGNAL_REF_OUTSIDE_POOL/);
  assert.throws(() => run([signal('red'), signal('red')]), /SIGNALS/);
  assert.throws(() => run([signal('red', { coverage: NaN })]), /SIGNALS/);
  assert.throws(() => rankMemoryHybrid(index, query('key'), { mode: 'hybrid', policy: fitted.policy,
    version: 2, poolKind: 'full-2000' }), /POLICY/);
  for (const poolKind of ['full-2000', 'full-10000'] as const) {
    assert.throws(() => fitMemoryHybridPolicy(index, development(), { ...v2Options, poolKind }), /POOL_KIND/);
    assert.equal(rankMemoryHybrid(buildMemoryHybridIndex([]), query('key'), { mode: 'dense', version: 2, poolKind }).reason, 'empty-index');
  }
  const large = buildMemoryHybridIndex(Array.from({ length: 5 }, (_, i) => candidate('extra-' + i, 'key')));
  assert.throws(() => rankMemoryHybrid(large, query('key'), { mode: 'dense', version: 2, poolKind: 'native-4' }), /POOL_KIND/);
});

// Hand-set coefficients below are arithmetic probes, never a trained policy or quality evidence.
function temporalProbe(feature: 'reference' | 'known' | 'inside' | 'before' | 'after'): MemoryHybridPolicyV3 {
  const coefficients = new Array<number>(25).fill(0);
  coefficients[{ reference: 20, known: 21, inside: 22, before: 23, after: 24 }[feature]] = 1;
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: 0, minimumGap: 0, counts: null };
  return { version: 3, featureSchema: MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA, pool: { kind: 'native-4' },
    coefficients, centers: new Array<number>(24).fill(0), scales: new Array<number>(24).fill(1),
    calibration: { lexical: calibration, dense: calibration, hybrid: calibration } };
}

test('v3 distinguishes unknown validity, declared open bounds and inclusive epoch-day endpoints', () => {
  const interval = { fromDay: 10, throughDay: 19 };
  const index = buildMemoryHybridIndex([
    { ...candidate('bounded', 'same'), validity: interval }, { ...candidate('missing', 'same'), validity: null },
    { ...candidate('open', 'same'), validity: { fromDay: null, throughDay: null } },
    { ...candidate('future', 'same'), validity: { fromDay: 21, throughDay: null } },
  ]);
  interval.throughDay = 99; // The copied index cannot acquire a changed validity interval.
  const scores = (feature: Parameters<typeof temporalProbe>[0], referenceDay: number | null) => new Map(
    rankMemoryHybrid(index, { ...query('same'), referenceDay }, { mode: 'hybrid', policy: temporalProbe(feature), ...v3Options }).ranked
      .map(hit => [hit.ref.id, hit.score]));
  const one = 1 / (1 + Math.exp(-1)), edge = scores('inside', 19);
  assert.equal(edge.get('bounded'), one); assert.equal(edge.get('open'), one);
  assert.equal(edge.get('missing'), 0.5); assert.equal(edge.get('future'), 0.5);
  assert.equal(scores('inside', 20).get('bounded'), 0.5);
  assert.ok(Math.abs(scores('after', 20).get('bounded')! - 1 / 3) < 1e-15);
  assert.ok(Math.abs(scores('before', 19).get('future')! - 1 / 4) < 1e-15);
  assert.equal(scores('known', 19).get('missing'), 0.5); assert.equal(scores('known', 19).get('open'), one);
  assert.ok([...scores('reference', null).values()].every(value => value === 0.5));
  assert.ok([...scores('inside', null).values()].every(value => value === 0.5));
  assert.equal(rankMemoryHybrid(index, { ...query('same'), referenceDay: 0 }, { mode: 'dense', ...v3Options }).ranked.length, 4);
  assert.throws(() => rankMemoryHybrid(index, { ...query('same'), referenceDay: 19.5 }, { mode: 'dense', ...v3Options }), /REFERENCE_DAY/);
  assert.throws(() => buildMemoryHybridIndex([{ ...candidate('bad', 'key'), validity: { fromDay: 20, throughDay: 19 } }]), /VALIDITY/);
  assert.equal(buildMemoryHybridIndex([{ ...candidate('one-day', 'key'), validity: { fromDay: 19, throughDay: 19 } }]).size, 1);
});

test('v3 learns historical versus corrected support without using referenceDay as the corpus clock', () => {
  const day = 86_400_000;
  const index = buildMemoryHybridIndex([
    { ...candidate('old', 'same declared fact'), metadata: { ...metadata, recordedAtMs: 40 * day }, validity: { fromDay: 10, throughDay: 19 } },
    { ...candidate('new', 'same declared fact'), metadata: { ...metadata, recordedAtMs: 40 * day }, validity: { fromDay: 20, throughDay: null } },
  ]);
  const examples: MemoryHybridDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) {
    const offset = partition === 'fit' ? 0 : 1;
    for (const [referenceDay, id] of [[12 + offset, 'old'], [23 + offset, 'new'], [5 + offset, null]] as const)
      examples.push({ familyId: partition + '-' + referenceDay, partition,
        query: { ...query('same declared fact'), asOfMs: 50 * day, referenceDay }, relevantRefs: id === null ? [] : [{ id, revision: 1 }] });
  }
  const fitted = fitMemoryHybridPolicy(index, examples, v3Options);
  assert.equal(fitted.policy.coefficients.length, 25); assert.equal(fitted.report.features.length, 24);
  assert.ok(fitted.report.coefficientL2Delta > 0); assert.equal(fitted.status, 'QUALIFIED');
  assert.ok(fitted.policy.coefficients[fitted.report.features.indexOf('inValidityInterval') + 1]! > 0);
  for (const example of examples.filter(row => row.partition === 'calibration')) {
    const result = rankMemoryHybrid(index, example.query, { mode: 'hybrid', policy: fitted.policy, ...v3Options });
    assert.deepEqual(result.hits.map(hit => hit.ref), example.relevantRefs);
    assert.equal(result.ranked.length, 2, 'date signals score the complete pool rather than removing an old or future version');
  }
  for (const [referenceDay, expected] of [[19, 'old'], [20, 'new']] as const)
    assert.equal(rankMemoryHybrid(index, { ...query('same declared fact'), asOfMs: 50 * day, referenceDay },
      { mode: 'hybrid', policy: fitted.policy, ...v3Options }).ranked[0]!.ref.id, expected);
  assert.throws(() => rankMemoryHybrid(index, { ...examples[0]!.query, asOfMs: 39 * day }, { mode: 'dense', ...v3Options }), /FUTURE_RECORD/);
});

test('v3 accepts the entire declared 2033 pool and still rejects a wrong size or a five-ref native pool', () => {
  const index = buildMemoryHybridIndex(Array.from({ length: 2033 }, (_, i) => candidate('row-' + i, 'same', i === 2032 ? 0 : 1)));
  const full = { version: 3 as const, pool: { kind: 'full' as const, expectedSize: 2033 } };
  assert.equal(rankMemoryHybrid(index, query('same'), { mode: 'dense', ...full }).ranked[0]!.ref.id, 'row-2032');
  assert.throws(() => rankMemoryHybrid(index, query('same'), { mode: 'dense', version: 3, pool: { kind: 'full', expectedSize: 2000 } }), /POOL_SIZE/);
  assert.throws(() => rankMemoryHybrid(index, query('same'), { mode: 'dense', version: 2, poolKind: 'full-2000' }), /POOL_KIND/);
  assert.throws(() => rankMemoryHybrid(buildMemoryHybridIndex([]), query('same'), { mode: 'dense', ...full }), /POOL_SIZE/);
  assert.equal(rankMemoryHybrid(buildMemoryHybridIndex([]), query('same'), { mode: 'dense', ...v3Options }).reason, 'empty-index');
  const five = buildMemoryHybridIndex(Array.from({ length: 5 }, (_, i) => candidate('five-' + i, 'same')));
  assert.throws(() => rankMemoryHybrid(five, query('same'), { mode: 'dense', ...v3Options }), /POOL_SIZE/);
  const policy: MemoryHybridPolicyV3 = { ...temporalProbe('known'), pool: full.pool };
  assert.throws(() => rankMemoryHybrid(index, query('same'), { mode: 'hybrid', policy, ...v3Options }), /POLICY/);
});

test('v3 exposes ranking ceilings and infeasible rejection without relaxing the frozen constraints', () => {
  const index = two(), fitted = fitMemoryHybridPolicy(index, development(), v3Options);
  const lexical = fitted.report.v3!.feasibility.lexical;
  assert.equal(lexical.correctTopWithoutRejection, 0); assert.equal(lexical.maximumCorrectAnswerableCoverage, 0);
  assert.equal(lexical.requiredCorrectTop, 2); assert.equal(lexical.failureReason, 'RANKING_CEILING');
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  const ambiguous: MemoryHybridDevelopmentExample[] = (['fit', 'calibration'] as const).flatMap(partition => [true, false].map(answerable => ({
    familyId: partition + '-' + answerable, partition, query: query('red key'), relevantRefs: answerable ? [{ id: 'red', revision: 1 }] : [],
  })));
  const impossible = fitMemoryHybridPolicy(index, ambiguous, v3Options);
  assert.equal(impossible.status, 'NO_QUALIFIED_POLICY');
  assert.equal(impossible.report.v3!.feasibility.dense.maximumCorrectAnswerableCoverage, 1);
  assert.equal(impossible.report.v3!.feasibility.dense.failureReason, 'NO_FEASIBLE_THRESHOLD');
  assert.equal(rankMemoryHybrid(index, ambiguous[0]!.query, { mode: 'hybrid', policy: impossible.policy, ...v3Options }).status, 'rejected');
});

test('v3 learns from low-ranked background within the same 32-negative budget without calibration leakage', () => {
  const cosine = (value: number) => [value, Math.sqrt(1 - value * value), ...new Array<number>(382).fill(0)];
  const candidates = [
    { ...candidate('positive', 'key'), embedding: cosine(0.8) },
    ...Array.from({ length: 48 }, (_, i) => ({ ...candidate('hard-' + String(i).padStart(2, '0'), 'key '.repeat(50 - i).trim()), embedding: cosine(0.95 - i * 0.001) })),
    ...Array.from({ length: 64 }, (_, i) => ({ ...candidate('background-' + String(i).padStart(2, '0'), 'other'), embedding: cosine(0.1),
      metadata: { ...metadata, importance: (i + 1) / 64 } })),
  ];
  const index = buildMemoryHybridIndex(candidates);
  const examples: MemoryHybridDevelopmentExample[] = (['fit', 'calibration'] as const).flatMap(partition => [true, false].map(answerable => ({
    familyId: partition + '-' + answerable, partition, query: query('key'), relevantRefs: answerable ? [{ id: 'positive', revision: 1 }] : [],
  })));
  // One optimizer step makes the supervision direction independently testable.
  const numericalOptions = { ...options, epochs: 1, maxNegativesPerQuery: 32 };
  const old = fitMemoryHybridPolicy(index, examples, numericalOptions);
  const newOptions: MemoryHybridV3FitOptions = { ...numericalOptions, version: 3, pool: { kind: 'full', expectedSize: candidates.length } };
  const fitted = fitMemoryHybridPolicy(index, examples, newOptions);
  const importance = fitted.report.features.indexOf('importance');
  assert.equal(old.policy.centers[importance], 0); assert.equal(old.policy.coefficients[importance + 1], 0);
  assert.ok(fitted.policy.centers[importance]! > 0); assert.ok(fitted.policy.coefficients[importance + 1]! < 0);
  assert.equal(fitted.report.fitPairs, old.report.fitPairs);
  assert.deepEqual(fitted.report.v3!.negativeSampling, { method: 'HALF_HARD_HALF_STABLE_REF_STRATA', maximumPerQuery: 32,
    hardPairs: 32, backgroundPairs: 32 });
  const reversed = fitMemoryHybridPolicy(buildMemoryHybridIndex([...candidates].reverse()), examples, newOptions);
  assert.deepEqual(reversed.policy.coefficients, fitted.policy.coefficients);
  const changedCalibration = examples.map(row => row.partition === 'calibration' ? { ...row,
    relevantRefs: row.relevantRefs.length ? [{ id: 'hard-00', revision: 1 }] : [] } : row);
  assert.deepEqual(fitMemoryHybridPolicy(index, changedCalibration, newOptions).policy.coefficients, fitted.policy.coefficients);
  assert.throws(() => fitMemoryHybridPolicy(index, examples, { ...newOptions, pool: { kind: 'full', expectedSize: candidates.length - 1 } }), /POOL_SIZE/);
});

test('v3 opt-in leaves legacy dimensions and missing-temporal numeric behavior intact', () => {
  const index = two(), examples = development(), v1 = fitMemoryHybridPolicy(index, examples, options);
  const v2 = fitMemoryHybridPolicy(index, examples, v2Options), v3 = fitMemoryHybridPolicy(index, examples, v3Options);
  assert.equal(v1.policy.coefficients.length, 10); assert.equal(v2.policy.coefficients.length, 20);
  assert.equal(v3.policy.coefficients.length, 25);
  assert.deepEqual(v3.policy.coefficients.slice(0, 20), v2.policy.coefficients);
  assert.ok(v3.policy.coefficients.slice(20).every(value => value === 0));
  assert.equal(Object.hasOwn(v1.report, 'v3'), false); assert.equal(Object.hasOwn(v2.report, 'v3'), false);
  for (const mode of ['lexical', 'dense', 'hybrid'] as const)
    assert.deepEqual(rankMemoryHybrid(index, examples[3]!.query, { mode, policy: v2.policy, ...v2Options }),
      rankMemoryHybrid(index, examples[3]!.query, { mode, policy: v3.policy, ...v3Options }));
  assert.throws(() => rankMemoryHybrid(index, { ...query('key'), referenceDay: 10 }, { mode: 'dense' }), /REFERENCE_DAY/);
  assert.throws(() => rankMemoryHybrid(index, { ...query('key'), referenceDay: 10 }, { mode: 'dense', ...v2Options }), /REFERENCE_DAY/);
});

test('v3 pooled fitting checks every native or explicitly sized full pool', () => {
  const first = two(), second = buildMemoryHybridIndex([candidate('red', 'red key'), candidate('blue', 'blue key', 1), candidate('extra', 'other', 3)]);
  const examples = development().map((row, i) => ({ ...row, index: i % 2 === 0 ? first : second }));
  assert.equal(fitMemoryHybridPolicyAcrossPools(examples, v3Options).policy.version, 3);
  assert.throws(() => fitMemoryHybridPolicyAcrossPools(examples, { ...v3Options, pool: { kind: 'full', expectedSize: 2 } }), /POOL_SIZE/);
});
