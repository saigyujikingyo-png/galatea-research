import assert from 'node:assert/strict';
import { test } from 'node:test';
import { calibrateMemoryConcepts, CONCEPT_DIMENSIONS, createMemoryConceptIndex } from '../src/memory-concept-core.ts';
import type { ConceptCalibration, ConceptDevSample, ConceptRecord, MemoryConceptIndex } from '../src/memory-concept-core.ts';

const vector = (...entries: [number, number][]) => {
  const values = Array<number>(CONCEPT_DIMENSIONS).fill(0);
  for (const [axis, value] of entries) values[axis] = value;
  return values;
};
const basis = (axis: number) => vector([axis, 1]);
const norm = (values: readonly number[]) => { const n = Math.hypot(...values); return values.map(value => value / n); };
// Independent evaluator arithmetic: no production cosine/ranking/metric import.
const dot = (a: readonly number[], b: readonly number[]) => {
  const aa = norm(a), bb = norm(b); return aa.reduce((sum, value, i) => sum + value * bb[i]!, 0);
};
const ref = (id: string, revision = 1) => ({ id, revision });
function record(id: string, axis = 0, options: Partial<ConceptRecord> = {}): ConceptRecord {
  return { ref: ref(id), rootEventRefs: [ref('root-' + id)], originalText: id, language: 'en',
    embedding384: basis(axis), observedAt: 0, validFrom: null, validTo: null, ...options };
}
const devSamples: ConceptDevSample[] = [0, 1, 2].flatMap(family => {
  const axis = family * 4, candidates = [
    { concept: 'first', prototype: basis(axis) }, { concept: 'second', prototype: basis(axis + 1) },
  ];
  return [
    { family: 'dev-' + family, candidates, query: vector([axis, .9], [axis + 2, Math.sqrt(.19)]), expectedConcept: 'first' },
    { family: 'dev-' + family, candidates, query: vector([axis + 1, .9], [axis + 2, Math.sqrt(.19)]), expectedConcept: 'second' },
    { family: 'dev-' + family, candidates, query: vector([axis, 1], [axis + 1, 1]), expectedConcept: null },
    { family: 'dev-' + family, candidates, query: basis(axis + 3), expectedConcept: null },
  ];
});
const calibration = calibrateMemoryConcepts({ embeddingRevision: 'synthetic-v1', devSamples });
const make = (fit: ConceptCalibration | null = calibration) => createMemoryConceptIndex({
  namespace: 'synthetic-concepts', embeddingRevision: 'synthetic-v1', calibration: fit, forgetHalfLifeMs: 1000,
});
const add = (index: MemoryConceptIndex, records: readonly ConceptRecord[], asOf = 0) =>
  index.upsert({ embeddingRevision: 'synthetic-v1', records, asOf });
const query = (index: MemoryConceptIndex, embedding384: number[], asOf = 0) => index.retrieve({
  embeddingRevision: 'synthetic-v1', embedding384, asOf, limit: 20, steps: 3, damping: .6, associationWeight: .5,
});

test('dev jointly selects similarity and margin; absent/incomplete dev stays uncalibrated', () => {
  assert.equal(calibration.status, 'CALIBRATED_ON_DEV');
  if (calibration.status !== 'CALIBRATED_ON_DEV') return;
  assert.equal(calibration.f1, 1); assert.equal(calibration.devSamples, 12); assert.equal(calibration.devFamilies, 3);
  assert(calibration.threshold > .7 && calibration.threshold < .9);
  assert(calibration.minMargin > 0 && calibration.minMargin < .9);
  assert.deepEqual(calibrateMemoryConcepts({ embeddingRevision: 'new', devSamples: [] }),
    { status: 'UNCALIBRATED', embeddingRevision: 'new', reason: 'NO_DEV' });
  assert.equal(calibrateMemoryConcepts({ embeddingRevision: 'new', devSamples: devSamples.filter(s => s.expectedConcept !== null) }).status, 'UNCALIBRATED');
  const unfit = make(null);
  const a = add(unfit, [record('a', 0, { originalText: 'rain' }), record('b', 0, { originalText: '雨', language: 'zh' })]);
  assert.notEqual(a.assignments[0]!.conceptId, a.assignments[1]!.conceptId);
  assert.equal(query(unfit, basis(0)).seedConceptId, null);
});

test('three-language paraphrases share a stable concept and preserve their original text', () => {
  const index = make(), texts = ['It is raining.', '正在下雨。', '雨が降っています。'];
  const output = add(index, texts.map((originalText, i) => record('language-' + i, 0, {
    originalText, language: ['en', 'zh', 'ja'][i]!, observedAt: i,
    embedding384: i === 0 ? basis(0) : vector([0, .96], [i + 20, .28]),
  })), 3);
  assert.equal(new Set(output.assignments.map(a => a.conceptId)).size, 1);
  const node = index.snapshot(3).concepts[0]!;
  assert.equal(node.rootSupport, 3); assert.deepEqual(node.members.map(m => m.originalText), texts);
  assert.equal(node.provisional, false); assert(Object.isFrozen(node.prototype));
  const sameText = make(null);
  add(sameText, [record('same1', 0, { originalText: 'Gift', language: 'en' }),
    record('same2', 0, { originalText: 'Gift', language: 'de' })]);
  assert.equal(sameText.snapshot(0).concepts.length, 2, 'homographs in different languages are not exact grouping');
});

test('independent-root incremental centroid matches a batch reference; replay does not learn or renew age', () => {
  const index = make(), a = record('a'), b = record('b', 0, { embedding384: vector([0, .96], [2, .28]) });
  add(index, [a]); const address = index.snapshot(0).concepts[0]!.conceptId;
  add(index, [b]); const before = index.snapshot(0).concepts[0]!;
  const expected = norm(a.embedding384).map((v, i) => (v + norm(b.embedding384)[i]!) / 2);
  before.centroid.forEach((v, i) => assert(Math.abs(v - expected[i]!) < 1e-13));
  const duplicate = add(index, [a, b]); assert.equal(duplicate.inserted, 0); assert.equal(duplicate.duplicates, 2);
  add(index, [record('alias', 0, { rootEventRefs: a.rootEventRefs, observedAt: 900,
    embedding384: vector([0, .97], [3, .2]) })], 1000);
  const after = index.snapshot(1000).concepts[0]!;
  assert.equal(after.conceptId, address); assert.equal(after.rootSupport, 2);
  assert.deepEqual(after.centroid, before.centroid); assert.equal(after.forget.ageMs, 1000);
  assert(after.forget.priority > 0); assert.equal(after.forget.kind, 'HEURISTIC_ONLY');
});

test('explicit corrections replace active versions without shifting the concept address', () => {
  const index = make(), old = record('old', 0, { originalText: 'The meeting is Monday.' });
  const original = add(index, [old]).assignments[0]!.conceptId;
  const corrected = record('correction', 1, { originalText: 'The meeting is Tuesday.', observedAt: 1, corrects: [old.ref] });
  const change = add(index, [corrected], 1);
  assert.equal(change.assignments[0]!.kind, 'CORRECTION'); assert.equal(change.assignments[0]!.conceptId, original);
  const node = index.snapshot(1).concepts[0]!;
  assert.deepEqual(node.members.map(m => m.ref.id), ['correction']); assert.deepEqual(node.prototype, basis(1));
  assert.equal(node.versions.find(v => v.ref.id === 'old')!.state, 'SUPERSEDED');
  const version = record('correction', 2, { ref: ref('correction', 2), observedAt: 2, corrects: [old.ref], validTo: 5 });
  add(index, [version], 2); assert.equal(index.snapshot(2).concepts[0]!.conceptId, original);
  assert.equal(index.snapshot(5).concepts.length, 0, 'expired correction does not resurrect corrected content');
});

test('future versions activate at their time; expiry does not restore earlier revisions', () => {
  const index = make(); add(index, [record('v')]);
  add(index, [record('v', 1, { ref: ref('v', 2), observedAt: 10, validFrom: 10, validTo: 20 })]);
  assert.equal(index.snapshot(0).concepts[0]!.members[0]!.ref.revision, 1);
  assert.equal(index.snapshot(10).concepts[0]!.members[0]!.ref.revision, 2);
  assert.equal(index.snapshot(20).concepts.length, 0);
  assert.throws(() => index.snapshot(19), /TIME_REVERSED/);
});

test('declared conflicts retain both source versions and do not claim inferred contradiction', () => {
  const index = make(), a = record('warm', 0, { originalText: 'The room is warm.' });
  add(index, [a, record('cold', 0, { originalText: 'The room is cold.', contradicts: [a.ref], observedAt: 1 })], 1);
  const node = index.snapshot(1).concepts[0]!;
  assert.equal(node.members.length, 2); assert.equal(node.conflicts.length, 1);
  assert.equal(node.conflicts[0]!.basis, 'DECLARED_ONLY');
  const unmarked = make(); add(unmarked, [a, record('opposite', 0, { originalText: 'The room is cold.' })]);
  assert.equal(unmarked.snapshot(0).concepts[0]!.conflicts.length, 0);
});

test('ambiguous midpoint has a provisional address and cannot contaminate later prototypes or edges', () => {
  const index = make(), b = vector([0, .5], [1, Math.sqrt(.75)]);
  const original = add(index, [record('a'), record('b', 1, { embedding384: b })]);
  const midpoint = basis(0).map((v, i) => v + b[i]!);
  const amb = add(index, [record('amb', 0, { embedding384: midpoint, rootEventRefs: [ref('root-a')] })]);
  assert.equal(amb.assignments[0]!.kind, 'AMBIGUOUS');
  const node = index.snapshot(0).concepts.find(n => n.conceptId === amb.assignments[0]!.conceptId)!;
  assert.equal(node.provisional, true); assert.equal(node.prototype, null); assert.equal(index.snapshot(0).edges.length, 0);
  const paraphrase = add(index, [record('new-a', 0, { embedding384: vector([0, .96], [2, .28]) })]);
  assert.equal(paraphrase.assignments[0]!.conceptId, original.assignments.find(a => a.ref.id === 'a')!.conceptId);
});

test('shared-root spreading reaches associated content with a reconstructible source path', () => {
  const index = make(), shared = ref('shared');
  add(index, [record('rain', 0, { rootEventRefs: [shared] }), record('umbrella', 1, { rootEventRefs: [shared] }),
    record('book', 2)]);
  const snapshot = index.snapshot(0); assert.equal(snapshot.edges.length, 1); assert.equal(snapshot.edges[0]!.weight, 1);
  const found = query(index, basis(0)), umbrella = found.candidates.find(c => c.ref.id === 'umbrella')!;
  assert.equal(umbrella.semanticScore, 0); assert(umbrella.associationScore > 0);
  assert.deepEqual(umbrella.associationPath[0]!.rootEventRefs, [shared]);
  assert.equal(found.candidates.find(c => c.ref.id === 'book')!.associationScore, 0);
  const noWalk = index.retrieve({ embeddingRevision: 'synthetic-v1', embedding384: basis(0), asOf: 0,
    limit: 20, steps: 0, damping: .6, associationWeight: .5 });
  assert.equal(noWalk.candidates.find(c => c.ref.id === 'umbrella')!.associationScore, 0);
});

test('retracting a root or source removes its vectors, candidates and edge support', () => {
  const index = make(), shared = ref('withdrawn-root');
  add(index, [record('withdrawn-a', 0, { rootEventRefs: [shared] }), record('withdrawn-b', 1, { rootEventRefs: [shared] }), record('retained', 2)]);
  assert.equal(index.retract([shared], 0).removed, 2);
  assert(!JSON.stringify(index.snapshot(0)).includes('withdrawn'));
  assert(!JSON.stringify(query(index, basis(0))).includes('withdrawn'));
  assert.equal(index.snapshot(0).edges.length, 0);
  assert.equal(index.retract([ref('retained')], 0).removed, 1); assert.equal(index.snapshot(0).concepts.length, 0);
});

test('embedding replacement preserves addresses, changes geometry and requires full coverage/new calibration', () => {
  const index = make(), a = record('a'), b = record('b'); add(index, [a, b]);
  const before = index.snapshot(0).concepts[0]!.conceptId;
  assert.throws(() => index.replaceEmbeddings({ embeddingRevision: 'v2', asOf: 0,
    updates: [{ ref: a.ref, embedding384: basis(3) }] }), /REEMBED_COVERAGE/);
  assert.equal(index.snapshot(0).embeddingRevision, 'synthetic-v1');
  index.replaceEmbeddings({ embeddingRevision: 'v2', asOf: 0,
    updates: [a, b].map(r => ({ ref: r.ref, embedding384: basis(3) })) });
  const after = index.snapshot(0); assert.equal(after.concepts[0]!.conceptId, before);
  assert.deepEqual(after.concepts[0]!.prototype, basis(3)); assert.equal(after.calibration.status, 'UNCALIBRATED');
  assert.throws(() => query(index, basis(3)), /EMBEDDING_REVISION/);
});

test('invalid batches leave the existing numerical projection unchanged', () => {
  const index = make(); add(index, [record('a')]); const before = index.snapshot(0);
  assert.throws(() => add(index, [record('b'), record('bad', 0, { embedding384: Array(384).fill(0) })]), /VECTOR/);
  assert.deepEqual(index.snapshot(0), before);
  assert.throws(() => add(index, [record('a', 0, { originalText: 'changed without revision' })]), /SOURCE_CHANGED/);
  assert.throws(() => add(index, [record('x', 0, { corrects: [ref('y')] }), record('y', 0, { corrects: [ref('x')] })]), /CORRECTION_CYCLE/);
  assert.deepEqual(index.snapshot(0), before);
  const mutable = basis(2); add(index, [record('c', 2, { embedding384: mutable })]); mutable[2] = 100;
  assert.equal(index.snapshot(0).concepts.find(n => n.members.some(m => m.ref.id === 'c'))!.prototype![2], 1);
});

for (const length of [2, 3]) test(`cross-batch correction cycle of length ${length} rejects atomically`, () => {
  const index = make(), ids = ['a', 'b', 'c'].slice(0, length);
  const first = ids.slice(0, -1).map((id, i) => record(id, 0, { corrects: [ref(ids[i + 1]!)] }));
  add(index, first);
  const before = index.snapshot(0), beforeQuery = query(index, basis(0));
  const tail = ids.at(-1)!;
  assert.throws(() => add(index, [record(tail, 0, { corrects: [ref(ids[0]!)] })], 1), /CONCEPT_CORRECTION_CYCLE/);
  // The rejected later batch must not commit records, assignments, aggregates or its time.
  assert.deepEqual(index.snapshot(0), before);
  assert.deepEqual(query(index, basis(0)), beforeQuery);
  assert.equal(add(index, first).duplicates, first.length);
  assert.equal(add(index, [record(tail)], 1).inserted, 1, 'an acyclic completion is still admissible');
});

for (const scenario of [
  { name: 'zero damping', damping: 0, steps: 1, target: 'b' },
  { name: 'underflow', damping: Number.MIN_VALUE, steps: 2, target: 'c' },
]) test(`zero-support propagation has no explanatory path: ${scenario.name}`, () => {
  const index = make(), ab = ref('root-ab'), bc = ref('root-bc');
  add(index, [record('a', 0, { rootEventRefs: [ab] }), record('b', 1, { rootEventRefs: [ab, bc] }),
    record('c', 2, { rootEventRefs: [bc] })]);
  const request = { embeddingRevision: 'synthetic-v1', embedding384: basis(0), asOf: 0,
    limit: 20, associationWeight: .5 };
  const result = index.retrieve({ ...request, damping: scenario.damping, steps: scenario.steps });
  assert.notEqual(result.seedConceptId, null);
  const target = result.candidates.find(candidate => candidate.ref.id === scenario.target)!;
  assert.equal(target.associationScore, 0);
  assert.deepEqual(target.associationPath, []);
  if (scenario.name === 'underflow') {
    const positive = index.retrieve({ ...request, damping: .6, steps: 2 }).candidates.find(candidate => candidate.ref.id === 'c')!;
    assert(positive.associationScore > 0);
    assert.equal(positive.associationPath.length, 2, 'a real positive multi-hop support path remains');
  }
});

function pairwiseF1(labels: string[], predicted: string[]) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
    const gold = labels[i] === labels[j], guess = predicted[i] === predicted[j];
    if (gold && guess) tp++; else if (guess) fp++; else if (gold) fn++;
  }
  return { tp, fp, fn, precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + fn ? tp / (tp + fn) : 0,
    f1: 2 * tp + fp + fn ? 2 * tp / (2 * tp + fp + fn) : 0 };
}

function nearestThreshold(): number {
  const samples = devSamples.map(sample => {
    const ranked = sample.candidates.map(c => ({ concept: c.concept, similarity: dot(sample.query, c.prototype) }))
      .sort((a, b) => b.similarity - a.similarity || a.concept.localeCompare(b.concept));
    return { expected: sample.expectedConcept, best: ranked[0]! };
  });
  const scores = [...new Set(samples.map(s => s.best.similarity))].sort((a, b) => a - b);
  const candidates = [-1, ...scores.slice(1).map((score, i) => (score + scores[i]!) / 2), 1];
  let threshold = -1, bestF1 = -1;
  for (const candidate of candidates) {
    let tp = 0, fp = 0, fn = 0;
    for (const sample of samples) {
      const prediction = sample.best.similarity >= candidate ? sample.best.concept : null;
      if (prediction !== null && prediction === sample.expected) tp++;
      else { if (prediction !== null) fp++; if (sample.expected !== null) fn++; }
    }
    const f1 = 2 * tp / (2 * tp + fp + fn || 1);
    if (f1 > bestF1 || (f1 === bestF1 && candidate > threshold)) { bestF1 = f1; threshold = candidate; }
  }
  return threshold;
}

function associationRecall() {
  let concept = 0, exact = 0, nearest = 0;
  for (let family = 0; family < 6; family++) {
    const index = make(), axis = 100 + family * 4, shared = ref('association-' + family);
    const inputs = [record('seed', axis, { rootEventRefs: [shared] }),
      record('target', axis + 1, { rootEventRefs: [shared] }),
      record('decoy', axis + 2, { embedding384: vector([axis, .4], [axis + 2, Math.sqrt(.84)]) })];
    add(index, inputs);
    if (query(index, basis(axis)).candidates.filter(c => c.ref.id !== 'seed')[0]?.ref.id === 'target') concept++;
    const lexical = inputs.filter(r => r.ref.id !== 'seed' && r.originalText === 'seed');
    if (lexical[0]?.ref.id === 'target') exact++;
    const embedding = inputs.filter(r => r.ref.id !== 'seed').map(r => ({ id: r.ref.id, score: dot(basis(axis), r.embedding384) }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
    if (embedding[0]?.id === 'target') nearest++;
  }
  return { queries: 6, k: 1, concept: concept / 6, exact: exact / 6, nearestEmbedding: nearest / 6 };
}

test('frozen synthetic mechanism comparison: exact grouping and nearest embedding baselines', {
  skip: process.env.CONCEPT_EVALUATION !== '1',
}, t => {
  assert.equal(calibration.status, 'CALIBRATED_ON_DEV'); if (calibration.status !== 'CALIBRATED_ON_DEV') return;
  const index = make(), inputs: ConceptRecord[] = [], labels: string[] = [];
  for (let family = 0; family < 6; family++) {
    const offset = 32 + family * 4, a = basis(offset), b = vector([offset, .5], [offset + 1, Math.sqrt(.75)]);
    const texts = [['Rain is falling', '正在下雨', '雨が降る'], ['Take an umbrella', '带上雨伞', '傘を持つ']];
    for (let language = 0; language < 3; language++) for (let concept = 0; concept < 2; concept++) {
      const center = concept === 0 ? a : b, embedding384 = center.map(v => v * (language ? .96 : 1));
      if (language) embedding384[offset + 2] = .28;
      inputs.push(record(`eval-${family}-${concept}-${language}`, offset, { originalText: `${texts[concept]![language]} ${family}`,
        language: ['en', 'zh', 'ja'][language]!, embedding384, observedAt: inputs.length }));
      labels.push(`family-${family}-concept-${concept}`);
    }
    inputs.push(record(`eval-${family}-amb`, offset, { embedding384: a.map((v, i) => v + b[i]!), observedAt: inputs.length }));
    labels.push(`family-${family}-ambiguous`);
  }
  const predicted: string[] = [], nearest: string[] = [], exact = new Map<string, string>(), baselineThreshold = nearestThreshold();
  for (const [i, input] of inputs.entries()) {
    predicted.push(add(index, [input], input.observedAt).assignments[0]!.conceptId);
    const ranked = inputs.slice(0, i).map((old, ordinal) => ({ ordinal, score: dot(input.embedding384, old.embedding384) }))
      .sort((a, b) => b.score - a.score || a.ordinal - b.ordinal);
    nearest.push(ranked[0] && ranked[0].score >= baselineThreshold ? nearest[ranked[0].ordinal]! : 'nearest-' + i);
    const exactKey = JSON.stringify([input.language, input.originalText]); if (!exact.has(exactKey)) exact.set(exactKey, 'exact-' + i);
  }
  const exactPredicted = inputs.map(input => exact.get(JSON.stringify([input.language, input.originalText]))!);
  const asOf = inputs.length, before = index.snapshot(asOf), beforeAddresses = new Map(before.concepts.flatMap(n => n.members.map(m => [m.ref.id, n.conceptId] as const)));
  assert.equal(add(index, inputs, asOf).duplicates, inputs.length);
  const afterReplay = index.snapshot(asOf);
  let stable = 0; for (const node of afterReplay.concepts) for (const member of node.members) if (beforeAddresses.get(member.ref.id) === node.conceptId) stable++;
  index.replaceEmbeddings({ embeddingRevision: 'synthetic-v2-rotation', asOf, updates: inputs.map(input => ({ ref: input.ref,
    embedding384: [input.embedding384[383]!, ...input.embedding384.slice(0, 383)] })) });
  const stableAfterReembed = index.snapshot(asOf).concepts.flatMap(n => n.members.map(m => beforeAddresses.get(m.ref.id) === n.conceptId)).filter(Boolean).length;
  const withdrawn = inputs.filter((_, i) => i % 7 === 0).map(input => input.ref);
  index.retract(withdrawn, asOf);
  const remaining = index.snapshot(asOf).concepts.flatMap(n => n.members);
  const leakage = remaining.filter(member => withdrawn.some(r => r.id === member.ref.id && r.revision === member.ref.revision)).length;
  const report = { protocol: 'core-concept-synthetic-v1', scope: 'AUTHOR_KNOWN_SYNTHETIC_GEOMETRY_NOT_MODEL_QUALITY',
    embeddingRevision: 'synthetic-v1', devFamilies: 3, evaluationFamilies: 6, samples: inputs.length,
    calibration, concept: pairwiseF1(labels, predicted), exact: pairwiseF1(labels, exactPredicted),
    nearestEmbedding: pairwiseF1(labels, nearest), nearestThreshold: baselineThreshold, stableAddresses: stable,
    stableAfterReembed, stabilityDenominator: beforeAddresses.size, associationRecallAt1: associationRecall(),
    revokedCandidateCount: leakage, realEmbeddingQuality: 'NOT_RUN', nliContradiction: 'NOT_RUN' };
  assert.equal(stable, beforeAddresses.size); assert.equal(stableAfterReembed, beforeAddresses.size); assert.equal(leakage, 0);
  assert(report.concept.f1 > report.exact.f1); assert(report.nearestEmbedding.fp > report.concept.fp);
  t.diagnostic('CONCEPT_EVALUATION=' + JSON.stringify(report));
});
