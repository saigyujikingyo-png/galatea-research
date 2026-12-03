import assert from 'node:assert/strict';
import test from 'node:test';
import { calibrateMemoryConcepts, createMemoryConceptIndex } from '../src/memory-concept-core.ts';
import type { ConceptRecord, ConceptRetrieval, ConceptSnapshot } from '../src/memory-concept-core.ts';
import { rankFusion, toHybridSignals, uniformFusionModel } from '../src/multimodal-memory-fusion.ts';
import type { FusionFeature, FusionItem } from '../src/multimodal-memory-fusion.ts';
import { buildMemoryHybridIndex, fitMemoryHybridPolicy, mapMemoryHybridQuerySignals, rankMemoryHybrid } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridDevelopmentExample, MemoryHybridV2FitOptions, MemoryHybridV3FitOptions } from '../src/memory-hybrid-retrieval.ts';
import type { ScenePacket } from '../src/scene.ts';

const ref = (id: string, revision = 1) => ({ id, revision });
const basis = (axis: number) => Array.from({ length: 384 }, (_, i) => i === axis ? 1 : 0);
const metadata = { recordedAtMs: null, importance: null, sourceReliability: null } as const;
const options: MemoryHybridV2FitOptions = { version: 2, poolKind: 'native-4', epochs: 200,
  learningRate: 0.1, l2: 0.001, maxNegativesPerQuery: 16,
  minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 };
const revision = 'developer-consumer-v1';
// Two developer arithmetic controls establish an actual calibrated input object.
// This is neither the concept quality experiment nor a formal development/sealed set.
function concepts(records: readonly ConceptRecord[]) {
  const candidates = [{ concept: 'left', prototype: basis(0) }, { concept: 'right', prototype: basis(1) }];
  const calibration = calibrateMemoryConcepts({ embeddingRevision: revision, devSamples: [
    { family: 'consumer-positive-control', query: basis(0), candidates, expectedConcept: 'left' },
    { family: 'consumer-negative-control', query: basis(2), candidates, expectedConcept: null },
  ] });
  assert.equal(calibration.status, 'CALIBRATED_ON_DEV');
  const core = createMemoryConceptIndex({ namespace: 'developer-consumer', embeddingRevision: revision,
    calibration, forgetHalfLifeMs: 1000 });
  core.upsert({ embeddingRevision: revision, asOf: 0, records });
  return core;
}
function record(id: string, axis: number, extra: Partial<ConceptRecord> = {}): ConceptRecord {
  return { ref: ref(id), rootEventRefs: [ref('root-' + id)], originalText: 'original ' + id, language: 'en',
    embedding384: basis(axis), observedAt: 0, validFrom: null, validTo: null, ...extra };
}
function memory(ids: readonly string[]) {
  return buildMemoryHybridIndex(ids.map(id => ({ ref: ref(id), text: 'shared', language: 'en' as const,
    embedding: basis(0), metadata })));
}
function retrieve(core: ReturnType<typeof concepts>, axis: number, asOf = 0) {
  return core.retrieve({ embeddingRevision: revision, embedding384: basis(axis), asOf,
    limit: 4, steps: 2, damping: 0.5, associationWeight: 0.5 });
}
const mediaRef = ref('developer-media');
function feature(modality: 'text' | 'image', values: readonly number[]): FusionFeature {
  return { modality, spaceId: 'developer-aligned-space', values, missingMask: values.map(() => false), quality: 1,
    provenance: { mediaSourceRef: mediaRef, encoderId: 'developer-' + modality, encoderRevision: '1', kind: 'synthetic' } };
}
function fusionItem(id: string, modality: 'text' | 'image', vector: readonly number[] | null): FusionItem {
  const scene: ScenePacket = { version: 2, ref: ref('scene-' + id), scopeRef: 'developer', epoch: { generation: 0, consentRevision: 0 },
    occurredAt: null, recordedAt: 0, applicability: { from: null, to: null }, sourceRefs: [mediaRef], tracks: [],
    objects: [0, 1].map(i => ({ id: 'object-' + i, typeClaim: ref('type-' + i), trackRef: null, identityClaim: null, attributeClaims: [] })),
    claims: [0, 1].map(i => ({ ...ref('type-' + i), kind: 'classification', subject: 'object-' + i, predicate: null,
      value: { kind: 'unknown', reason: 'not_observed' }, origin: 'observation', verification: 'not_verified', sourceRefs: [mediaRef], occurredAt: null })),
    relations: [], anchors: [], geometry: { kind: 'unknown' }, residuals: [] };
  const features = vector === null ? [] : [feature(modality, vector)];
  return { id, scene, features, objects: [{ objectId: 'object-0', features }, { objectId: 'object-1', features: [] }] };
}

test('actual concept retrieval and corrected multimodal outputs feed one learned Q policy and rejection path', () => {
  const core = concepts([record('a', 0), record('b', 1)]), index = memory(['a', 'b']);
  const snapshot = core.snapshot(0), model = uniformFusionModel();
  const examples: MemoryHybridDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) for (const target of ['a', 'b', null]) {
    const concept = retrieve(core, target === 'a' ? 0 : target === 'b' ? 1 : 2);
    const multimodal = toHybridSignals(rankFusion(fusionItem('query', 'text', [1, 0]),
      ['a', 'b'].map(id => fusionItem('media-' + id, 'image', target === null ? null : id === target ? [1, 0] : [-1, 0])), model, () => true));
    const signals = mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept, conceptSnapshot: snapshot, multimodal,
      multimodalRefs: ['a', 'b'].map(id => ({ id: 'media-' + id, ref: ref(id) })) });
    if (target !== null) {
      assert.equal(signals.find(row => row.ref.id === target)!.conceptAssociation, 1);
      assert.equal(signals.find(row => row.ref.id === target)!.multimodalScore, 1,
        'the corrected object denominator must preserve exact similarity despite the featureless second object');
    } else assert.ok(signals.every(row => row.conceptAssociation === null && row.multimodalScore === null));
    examples.push({ familyId: partition + '-direct-consumer-' + target, partition,
      query: { text: 'shared', embedding: basis(0), limit: 2, asOfMs: 0, signals },
      relevantRefs: target === null ? [] : [ref(target)] });
  }
  const fitted = fitMemoryHybridPolicy(index, examples, options);
  assert.equal(fitted.status, 'QUALIFIED');
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.dense.status, 'NO_QUALIFIED_POLICY');
  for (const name of ['conceptAssociation', 'multimodalScore'])
    assert.ok(fitted.policy.coefficients[fitted.report.features.indexOf(name) + 1]! > 0);
  for (const row of examples.filter(value => value.partition === 'calibration')) {
    const result = rankMemoryHybrid(index, row.query, { mode: 'hybrid', policy: fitted.policy, version: 2, poolKind: 'native-4' });
    assert.deepEqual(result.hits.map(hit => hit.ref), row.relevantRefs);
  }
});

test('actual conflict declarations are limited to current exact pool members and do not imply truth', () => {
  const core = concepts([record('a', 0), record('b', 0, { contradicts: [ref('a')] }), record('outside', 1)]);
  const concept = retrieve(core, 0), snapshot = core.snapshot(0), index = memory(['a', 'b']);
  const mapped = mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept, conceptSnapshot: snapshot });
  assert.deepEqual(mapped.map(row => [row.ref.id, row.conflictSupport]), [['a', 1], ['b', 1]]);
  assert.ok(mapped.every(row => !Object.hasOwn(row, 'conceptId') && !Object.hasOwn(row, 'originalText')));
  const onlyA = mapMemoryHybridQuerySignals(memory(['a']), { asOfMs: 0, concept, conceptSnapshot: snapshot });
  assert.equal(onlyA[0]!.conflictSupport, 0, 'a declaration to an unapproved endpoint is outside this numerical pool');
  const absentSnapshot = mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept });
  assert.ok(absentSnapshot.every(row => row.conflictSupport === null));
  const wrongRevision = buildMemoryHybridIndex([{ ref: ref('a', 2), text: 'shared', language: 'en', embedding: basis(0), metadata }]);
  assert.deepEqual(mapMemoryHybridQuerySignals(wrongRevision, { asOfMs: 0, concept, conceptSnapshot: snapshot }), []);
  core.retract([ref('b')], 1);
  const current = mapMemoryHybridQuerySignals(index, { asOfMs: 1, concept: retrieve(core, 0, 1), conceptSnapshot: core.snapshot(1) });
  assert.deepEqual(current.map(row => [row.ref.id, row.conflictSupport]), [['a', 0]]);
});

test('mapping requires matching snapshot time and exact multimodal ref bindings and preserves observed zero', () => {
  const core = concepts([record('a', 0), record('b', 1)]), index = memory(['a', 'b']);
  const concept = retrieve(core, 0), snapshot = core.snapshot(0);
  assert.throws(() => mapMemoryHybridQuerySignals(index, { asOfMs: 1, concept }), /SIGNAL_TIME/);
  assert.throws(() => mapMemoryHybridQuerySignals(index, { asOfMs: 1, conceptSnapshot: snapshot }), /SIGNAL_TIME/);
  const raw = toHybridSignals(rankFusion(fusionItem('query', 'text', [1, 0]),
    [fusionItem('negative', 'image', [-1, 0]), fusionItem('missing', 'image', null)], uniformFusionModel(), () => true));
  const bindings = [{ id: 'negative', ref: ref('a') }, { id: 'missing', ref: ref('b') }];
  const mapped = mapMemoryHybridQuerySignals(index, { asOfMs: 0, multimodal: raw, multimodalRefs: bindings });
  assert.equal(mapped.length, 1); assert.equal(mapped[0]!.multimodalScore, 0);
  assert.equal(mapped[0]!.coverage, 1); assert.equal(mapped[0]!.disagreement, 0);
  assert.throws(() => mapMemoryHybridQuerySignals(index, { asOfMs: 0, multimodal: raw }), /SIGNAL_BINDING/);
  assert.throws(() => mapMemoryHybridQuerySignals(index, { asOfMs: 0, multimodal: raw,
    multimodalRefs: [{ id: 'negative', ref: ref('a', 2) }, bindings[1]!] }), /SIGNAL_REF_OUTSIDE_POOL/);
  assert.throws(() => mapMemoryHybridQuerySignals(index, { asOfMs: 0, multimodal: raw,
    multimodalRefs: [bindings[0]!, { id: 'missing', ref: ref('a') }] }), /SIGNAL_BINDING/);
  const uncalibrated: ConceptRetrieval = { ...concept, calibrationStatus: 'UNCALIBRATED' };
  assert.deepEqual(mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept: uncalibrated }), []);
  const noSeed: ConceptRetrieval = { ...concept, seedConceptId: null };
  assert.deepEqual(mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept: noSeed }), []);
  const emptySnapshot: ConceptSnapshot = { ...snapshot, concepts: [], edges: [] };
  assert.deepEqual(mapMemoryHybridQuerySignals(index, { asOfMs: 0, conceptSnapshot: emptySnapshot }), []);
});

test('actual concept retrieval is jointly learned through v3 over all 2033 approved candidates', () => {
  const core = concepts([record('a', 0), record('b', 1)]), snapshot = core.snapshot(0);
  const ids = ['a', 'b', ...Array.from({ length: 2031 }, (_, i) => 'background-' + i)], index = memory(ids);
  assert.equal(index.size, 2033);
  const examples: MemoryHybridDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) for (const target of ['a', 'b', null]) {
    const concept = retrieve(core, target === 'a' ? 0 : target === 'b' ? 1 : 2);
    const signals = mapMemoryHybridQuerySignals(index, { asOfMs: 0, concept, conceptSnapshot: snapshot });
    assert.ok(signals.every(row => row.ref.id === 'a' || row.ref.id === 'b'));
    examples.push({ familyId: partition + '-full-consumer-' + target, partition,
      query: { text: 'shared', embedding: basis(0), asOfMs: 0, referenceDay: null, limit: 5, signals },
      relevantRefs: target === null ? [] : [ref(target)] });
  }
  // Do not pass the v2 poolKind into a v3 selection.
  const { poolKind: _legacyPool, ...legacyValues } = options;
  const actualOptions: MemoryHybridV3FitOptions = { ...legacyValues, version: 3, pool: { kind: 'full', expectedSize: 2033 } };
  const fitted = fitMemoryHybridPolicy(index, examples, actualOptions);
  assert.equal(fitted.status, 'QUALIFIED'); assert.equal(fitted.policy.coefficients.length, 25);
  assert.equal(fitted.report.metadataAvailable.recordedAtMs, 0);
  assert.equal(fitted.policy.calibration.lexical.status, 'NO_QUALIFIED_POLICY');
  assert.equal(fitted.policy.calibration.dense.status, 'NO_QUALIFIED_POLICY');
  for (const example of examples.filter(row => row.partition === 'calibration')) {
    const result = rankMemoryHybrid(index, example.query, { mode: 'hybrid', policy: fitted.policy, version: 3, pool: actualOptions.pool });
    assert.deepEqual(result.hits.map(hit => hit.ref), example.relevantRefs);
  }
  assert.ok(fitted.policy.coefficients[fitted.report.features.indexOf('conceptAssociation') + 1]! > 0);
  assert.throws(() => rankMemoryHybrid(index, examples[3]!.query, { mode: 'hybrid', policy: fitted.policy,
    version: 3, pool: { kind: 'full', expectedSize: 2000 } }), /POLICY/);
});
