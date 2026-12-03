import assert from 'node:assert/strict';
import test from 'node:test';
import { calibrateMemoryConcepts } from '../src/memory-concept-core.ts';
import { prepareMemoryConceptQuery } from '../src/memory-concept-query.ts';
import type { MemoryConceptCandidate, MemoryConceptQueryInput, MemoryConceptQueryOutput } from '../src/memory-concept-query.ts';
import { fitMemoryHybridPolicyAcrossPools, mapMemoryHybridQuerySignals, rankMemoryHybrid } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridPolicyV2, MemoryHybridPooledDevelopmentExample, MemoryHybridQuery,
  MemoryHybridV2FitOptions } from '../src/memory-hybrid-retrieval.ts';

// Author-known synthetic mechanism controls only: no bank, E5, model or quality acceptance.
const revision = 'synthetic-concept-query-mechanism-v1';
const ref = (id: string, revision = 1) => ({ id, revision });
const basis = (axis: number): number[] => Array.from({ length: 384 }, (_, i) => i === axis ? 1 : 0);
const metadata = { recordedAtMs: null, importance: null, sourceReliability: null } as const;
const request = (axis = 0, limit = 4, asOfMs = 10) => ({ text: 'lookup', embedding: basis(axis), limit, asOfMs });
function candidate(id: string, axis: number, extra: Partial<MemoryConceptCandidate> = {}): MemoryConceptCandidate {
  return { ref: ref(id), text: 'original ' + id, language: 'en', embedding: basis(axis), metadata,
    rootEventRefs: [ref('root-' + id)], observedAt: 0, validFrom: null, validTo: null, ...extra };
}
function mechanismCalibration() {
  const runner = basis(301); runner[300] = 0.6; runner[301] = 0.8;
  const candidates = [{ concept: 'anchor', prototype: basis(300) }, { concept: 'runner', prototype: runner }];
  return calibrateMemoryConcepts({ embeddingRevision: revision, devSamples: [
    { family: 'mechanism-positive', query: basis(300), candidates, expectedConcept: 'anchor' },
    { family: 'mechanism-negative', query: basis(302), candidates, expectedConcept: null },
  ] });
}
function triangle(prefix: string): MemoryConceptCandidate[] {
  const shared = ref(prefix + '-event');
  // Equal lexical evidence for target/decoy; ordinal tie-breaking favors the decoy.
  return [candidate(prefix + '-decoy', 2, { text: 'lookup copper' }),
    candidate(prefix + '-seed', 0, { text: 'anchor memory', rootEventRefs: [shared] }),
    candidate(prefix + '-target', 1, { text: 'lookup silver', rootEventRefs: [shared] })];
}
function prepare(candidates: readonly MemoryConceptCandidate[], extra: Partial<MemoryConceptQueryInput> = {}) {
  return prepareMemoryConceptQuery({ namespace: 'mechanism', embeddingRevision: revision,
    calibration: mechanismCalibration(), forgetHalfLifeMs: 1000, candidates, query: request(),
    steps: 3, damping: 0.6, associationWeight: 0.5, ...extra });
}
function withoutAssociation(query: MemoryHybridQuery): MemoryHybridQuery {
  return { ...query, signals: query.signals!.map(signal => ({ ...signal, conceptAssociation: null })) };
}
const fitOptions: MemoryHybridV2FitOptions = { version: 2, poolKind: 'native-4', epochs: 300,
  learningRate: 0.1, l2: 0.001, maxNegativesPerQuery: 3,
  minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 };
function fitPolicy() {
  const examples: MemoryHybridPooledDevelopmentExample[] = [];
  for (const partition of ['fit', 'calibration'] as const) for (const answerable of [true, false]) {
    const familyId = 'q-' + partition + '-' + answerable, candidates = triangle(familyId);
    const prepared = prepare(candidates, { namespace: familyId, query: request(answerable ? 0 : 3) });
    // Labels supervise the fitter only; they never enter candidates, core or query features.
    examples.push({ familyId, partition, index: prepared.index, query: prepared.query,
      relevantRefs: answerable ? [candidates[2]!.ref] : [] });
  }
  return fitMemoryHybridPolicyAcrossPools(examples, fitOptions);
}
function rank(prepared: MemoryConceptQueryOutput, policy: MemoryHybridPolicyV2, query = prepared.query) {
  return rankMemoryHybrid(prepared.index, query, { mode: 'hybrid', policy, version: 2, poolKind: 'native-4' });
}
const signalFor = (prepared: MemoryConceptQueryOutput, id: string, revision = 1) =>
  prepared.query.signals!.find(signal => signal.ref.id === id && signal.ref.revision === revision);
const hitFor = (prepared: MemoryConceptQueryOutput, id: string) => prepared.concept.candidates.find(hit => hit.ref.id === id)!;

test('mechanism: real core/map/fitted Q changes a non-seed rank and retains no-gain counterexamples', () => {
  const fitted = fitPolicy();
  assert.equal(fitted.status, 'QUALIFIED');
  assert.equal(fitted.report.features.length, 19);
  assert.equal(fitted.policy.coefficients.length, 20);
  const candidates = triangle('evaluation'), prepared = prepare(candidates);
  const target = hitFor(prepared, 'evaluation-target');
  assert.notEqual(target.conceptId, prepared.concept.seedConceptId);
  assert.ok(target.associationScore > 0 && target.associationPath.length > 0);
  assert.deepEqual(target.associationPath[0]!.rootEventRefs, [ref('evaluation-event')]);
  assert.deepEqual(prepared.query.signals, mapMemoryHybridQuerySignals(prepared.index, {
    asOfMs: prepared.query.asOfMs, concept: prepared.concept, conceptSnapshot: prepared.snapshot }));
  assert.equal(rank(prepared, fitted.policy).hits[0]?.ref.id, 'evaluation-target');
  assert.equal(rank(prepared, fitted.policy, withoutAssociation(prepared.query)).ranked[0]?.ref.id, 'evaluation-decoy');
  const noAnswer = prepare(triangle('evaluation-no-answer'), { query: request(3) });
  assert.equal(noAnswer.concept.seedConceptId, null);
  assert.equal(rank(noAnswer, fitted.policy).status, 'rejected');

  const uncalibrated = prepare(candidates, { calibration: null });
  assert.equal(uncalibrated.concept.calibrationStatus, 'UNCALIBRATED');
  assert.equal(uncalibrated.concept.seedConceptId, null);
  assert.equal(uncalibrated.snapshot.edges.length, 1);
  assert.ok(uncalibrated.concept.candidates.every(hit => hit.associationScore === 0 && hit.associationPath.length === 0));
  assert.ok(uncalibrated.query.signals!.every(signal => signal.conceptAssociation === null));
  assert.deepEqual(rank(uncalibrated, fitted.policy), rank(uncalibrated, fitted.policy, withoutAssociation(uncalibrated.query)));

  // Keep this false exact merge: differing roots do not prove different concepts.
  // No gold entity/fact label is supplied to split it for a favorable result.
  const merged = prepare(candidates.map((row, i) => i === 2 ? { ...row, text: candidates[0]!.text } : row));
  assert.equal(hitFor(merged, 'evaluation-target').conceptId, hitFor(merged, 'evaluation-decoy').conceptId);
  assert.equal(signalFor(merged, 'evaluation-target')!.conceptAssociation, signalFor(merged, 'evaluation-decoy')!.conceptAssociation);
  assert.equal(rank(merged, fitted.policy).ranked[0]?.ref.id, 'evaluation-decoy');
  assert.equal(rank(merged, fitted.policy, withoutAssociation(merged.query)).ranked[0]?.ref.id, 'evaluation-decoy');
});

test('mechanism: native four rebuilds without external seed/bridge and empty pools never fall back', () => {
  const rows = triangle('pool'), left = ref('left-event'), right = ref('right-event');
  const all = [rows[0]!, { ...rows[1]!, rootEventRefs: [left] }, { ...rows[2]!, rootEventRefs: [right] },
    candidate('bridge', 4, { rootEventRefs: [left, right] }), candidate('noise-one', 5), candidate('noise-two', 6)];
  const complete = prepare(all), target = hitFor(complete, 'pool-target');
  assert.equal(complete.index.size, 6);
  assert.ok(target.associationScore > 0 && target.associationPath.length === 2);
  const native = prepare([all[0]!, all[2]!, all[4]!, all[5]!]);
  assert.notStrictEqual(native.index, complete.index);
  assert.equal(native.index.size, 4);
  assert.equal(native.concept.seedConceptId, null);
  assert.deepEqual(native.snapshot.edges, []);
  assert.ok(native.query.signals!.every(signal => signal.conceptAssociation === null));
  assert.ok(native.snapshot.concepts.flatMap(node => node.members).every(member =>
    member.ref.id !== 'pool-seed' && member.ref.id !== 'bridge'));
  const empty = prepare([]);
  assert.equal(empty.index.size, 0);
  assert.deepEqual(empty.concept.candidates, []);
  assert.deepEqual(empty.snapshot.concepts, []);
  assert.deepEqual(empty.query.signals, []);
  assert.equal(rankMemoryHybrid(empty.index, empty.query, { mode: 'dense', version: 2, poolKind: 'native-4' }).reason, 'empty-index');
});

test('mechanism: new source revisions and caller withdrawal leave no old pool state', () => {
  const rows = triangle('revision'), original = structuredClone(rows), before = prepare(rows);
  assert.ok(hitFor(before, 'revision-target').associationScore > 0);
  const changed = rows.map((row, i) => i === 2 ? { ...row, ref: ref(row.ref.id, 2),
    rootEventRefs: [ref('replacement-event', 2)] } : row);
  const after = prepare(changed);
  assert.notStrictEqual(after.index, before.index);
  assert.deepEqual(hitFor(after, 'revision-target').ref, ref('revision-target', 2));
  assert.equal(hitFor(after, 'revision-target').associationScore, 0);
  assert.equal(signalFor(after, 'revision-target', 1), undefined);
  assert.equal(signalFor(after, 'revision-target', 2)!.conceptAssociation, 0);
  assert.deepEqual(after.snapshot.edges, []);
  const removed = prepare(changed.filter(row => row.ref.id !== 'revision-target'));
  assert.equal(removed.index.size, 2);
  assert.ok(removed.concept.candidates.every(hit => hit.ref.id !== 'revision-target'));
  assert.ok(removed.query.signals!.every(signal => signal.ref.id !== 'revision-target'));
  assert.deepEqual(rows, original);
});

test('mechanism: Float32 input and exact provenance are copied; injected query signals are never read', () => {
  const source = ref('original', 7), root = ref('event', 3);
  const row = { ...candidate('original', 0), ref: source, rootEventRefs: [root], text: '  LOOKUP Copper  ',
    embedding: Float32Array.from(basis(0)), validity: null, validFrom: 0, validTo: 20 };
  // Structural extensions exercise forwarding without importing unavailable Q V3 types.
  const suppliedQuery = { ...request(), embedding: Float32Array.from(basis(0)), referenceDay: -100 };
  const injected = { ...suppliedQuery };
  Object.defineProperty(injected, 'signals', { enumerable: true, get() { throw new Error('CALLER_SIGNALS_READ'); } });
  assert.throws(() => prepare([row], { query: injected }), /MEMORY_CONCEPT_QUERY_SIGNALS/);
  const prepared = prepare([row], { query: suppliedQuery });
  assert.equal(Reflect.get(prepared.query, 'referenceDay'), -100);
  assert.equal(prepared.concept.asOf, suppliedQuery.asOfMs);
  assert.equal(prepared.snapshot.asOf, suppliedQuery.asOfMs);
  assert.equal(row.validity, null); // Never infer core interval bounds from this unknown Q field.
  assert.notStrictEqual(prepared.query, suppliedQuery);
  assert.notStrictEqual(prepared.query.embedding, suppliedQuery.embedding);
  assert.ok(Array.isArray(prepared.query.embedding) && Object.isFrozen(prepared.query.embedding));
  assert.ok(Object.isFrozen(prepared) && Object.isFrozen(prepared.query));
  const member = prepared.snapshot.concepts[0]!.members[0]!;
  assert.equal(member.originalText, '  LOOKUP Copper  ');
  assert.deepEqual(member.ref, ref('original', 7));
  assert.deepEqual(member.rootEventRefs, [ref('event', 3)]);
  row.embedding.fill(0); suppliedQuery.embedding.fill(0); source.revision = 8; root.revision = 4;
  row.text = 'changed input'; suppliedQuery.text = 'changed query';
  assert.equal(prepared.query.text, 'lookup');
  assert.equal(prepared.query.embedding[0], 1);
  assert.equal(member.originalText, '  LOOKUP Copper  ');
  assert.deepEqual(member.ref, ref('original', 7));
  assert.deepEqual(member.rootEventRefs, [ref('event', 3)]);
  assert.deepEqual(rankMemoryHybrid(prepared.index, prepared.query,
    { mode: 'dense', version: 3, pool: { kind: 'native-4' } }).hits[0]!.ref, ref('original', 7));
});

test('mechanism: same-root aliases and root revisions add members but not independent support', () => {
  const rows = triangle('alias'), before = prepare(rows);
  const aliases = [rows[1]!, rows[2]!].flatMap(row => [1, 2].map(revision => ({ ...row,
    ref: ref(row.ref.id + '-alias-' + revision), rootEventRefs: [ref('alias-event', revision)], observedAt: 1 })));
  const after = prepare([...rows, ...aliases]);
  assert.equal(after.index.size, 7); // Different source refs remain distinct Q candidates.
  for (const node of before.snapshot.concepts) {
    const updated = after.snapshot.concepts.find(other => other.conceptId === node.conceptId)!;
    assert.equal(updated.rootSupport, node.rootSupport);
    assert.deepEqual(updated.prototype, node.prototype);
  }
  assert.equal(after.snapshot.edges.length, 1);
  assert.equal(after.snapshot.edges[0]!.weight, before.snapshot.edges[0]!.weight);
  assert.deepEqual(after.snapshot.edges[0]!.rootEventRefs, [ref('alias-event', 2)]);
  for (const row of rows) assert.equal(signalFor(after, row.ref.id)!.conceptAssociation,
    signalFor(before, row.ref.id)!.conceptAssociation);
});

test('mechanism: core timing can exclude records while Q retains the complete pool and original metadata', () => {
  const rows = [candidate('version', 0), candidate('version', 1, { ref: ref('version', 2),
    observedAt: 2, validFrom: 2, validTo: 10 }), candidate('future', 2, { observedAt: 11 }), candidate('active', 3)];
  const prepared = prepare(rows);
  assert.equal(prepared.index.size, 4);
  assert.deepEqual(prepared.concept.candidates.map(hit => hit.ref), [ref('active')]);
  assert.deepEqual(prepared.snapshot.concepts.flatMap(node => node.members.map(member => member.ref)), [ref('active')]);
  assert.equal(signalFor(prepared, 'version', 1), undefined);
  assert.equal(signalFor(prepared, 'version', 2), undefined);
  assert.equal(signalFor(prepared, 'future'), undefined);
  // Q recordedAtMs remains null, not future observedAt; expired revisions are not silently removed.
  const ranked = rankMemoryHybrid(prepared.index, prepared.query, { mode: 'dense', version: 2, poolKind: 'native-4' });
  assert.equal(ranked.ranked.length, 4);
  for (const row of rows) assert.ok(ranked.ranked.some(hit => hit.ref.id === row.ref.id && hit.ref.revision === row.ref.revision));
});

test('mechanism: caller correction and contradiction refs reach core without becoming truth or permission', () => {
  const original = candidate('old', 0), peer = candidate('peer', 2);
  const corrected = candidate('correction', 1, { observedAt: 1, corrects: [original.ref], contradicts: [peer.ref] });
  const prepared = prepare([original, peer, corrected]);
  assert.equal(prepared.index.size, 3);
  assert.ok(prepared.concept.candidates.every(hit => hit.ref.id !== 'old'));
  const conflicts = prepared.snapshot.concepts.flatMap(node => node.conflicts);
  assert.equal(conflicts.length, 1);
  assert.equal(conflicts[0]!.basis, 'DECLARED_ONLY');
  assert.equal(signalFor(prepared, 'correction')!.conflictSupport, 1);
  assert.equal(signalFor(prepared, 'peer')!.conflictSupport, 1);
  assert.equal(signalFor(prepared, 'old'), undefined);
});

function many(size: number): MemoryConceptCandidate[] {
  const rows = triangle('large');
  // Exact aliases avoid thousands of separate O(n^2 * dimensions) prototype comparisons.
  for (let i = rows.length; i < size; i++) rows.push({ ...rows[0]!, ref: ref('filler-' + String(i).padStart(4, '0')), observedAt: 1 });
  return rows;
}
for (const size of [129, 2000, 2033]) test('mechanism: complete ' + size + '-record input survives the core 128-hit cap', () => {
  const prepared = prepare(many(size), { query: request(0, 1) });
  assert.equal(prepared.index.size, size);
  assert.equal(prepared.snapshot.concepts.reduce((sum, node) => sum + node.members.length, 0), size);
  assert.equal(prepared.concept.candidates.length, 128);
  assert.equal(prepared.query.limit, 1);
  assert.equal(prepared.query.signals!.length, size);
  const returned = new Set(prepared.concept.candidates.map(hit => JSON.stringify(hit.ref)));
  const omitted = prepared.query.signals!.filter(signal => !returned.has(JSON.stringify(signal.ref)));
  assert.equal(omitted.length, size - 128);
  assert.ok(omitted.every(signal => signal.conceptAssociation === null && signal.conflictSupport === 0));
  assert.ok(prepared.query.signals!.some(signal => signal.conceptAssociation === 0));
  // V3 ranks all three exact full pools, including 129/2033.
  const v3 = rankMemoryHybrid(prepared.index, prepared.query,
    { mode: 'dense', version: 3, pool: { kind: 'full', expectedSize: size } });
  assert.equal(prepared.index.size, size);
  assert.equal(v3.ranked.length, 1);
  assert.deepEqual(v3.ranked[0]!.ref, ref('large-seed'));
  assert.throws(() => rankMemoryHybrid(prepared.index, prepared.query,
    { mode: 'dense', version: 3, pool: { kind: 'full', expectedSize: size - 1 } }), /MEMORY_HYBRID_POOL_SIZE/);
  // Keep the existing V2 control only for its supported 2000-record pool.
  if (size === 2000) {
    const result = rankMemoryHybrid(prepared.index, prepared.query, { mode: 'dense', version: 2, poolKind: 'full-2000' });
    assert.equal(result.ranked.length, 1);
    assert.deepEqual(result.ranked[0]!.ref, ref('large-seed'));
  }
});

test('mechanism: capacity, duplicate refs, incompatible vectors and calibration revisions reject explicitly', () => {
  const rows = triangle('invalid');
  assert.throws(() => prepare(many(2049)), /CONCEPT_CAPACITY/);
  assert.throws(() => prepare([rows[0]!, rows[0]!]), /MEMORY_HYBRID_CANDIDATE/);
  for (const embedding of [basis(0).slice(1), basis(0).map(value => value * 2), Array<number>(384).fill(0)]) {
    assert.throws(() => prepare([{ ...rows[0]!, embedding }]), /MEMORY_HYBRID_EMBEDDING_(SIZE|UNIT_NORM)/);
    assert.throws(() => prepare(rows, { query: { ...request(), embedding } }), /MEMORY_HYBRID_EMBEDDING_(SIZE|UNIT_NORM)/);
  }
  const calibration = calibrateMemoryConcepts({ embeddingRevision: 'other-revision', devSamples: [] });
  assert.throws(() => prepare(rows, { calibration }), /CONCEPT_EMBEDDING_REVISION/);
});
