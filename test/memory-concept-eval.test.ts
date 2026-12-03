import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { captureConceptsSynthetic, conceptEvalSha256, CONCEPT_EVAL_BUDGET, decodeConceptCaptureConfig, decodeConceptRoster,
  decodeConceptTargets, decodeConceptDeriveConfig, deriveConceptsSynthetic, freezeConceptsSynthetic, inspectConceptArtifactManifestSynthetic, loadConceptsSynthetic,
  readConceptCaptureMetadata, readConceptCaptureMetadataSynthetic } from '../scripts/memory-concept-eval.ts';
import type { ConceptCaptureResult, ConceptFilePin, ConceptRoster, ConceptTargetRef, FrozenConceptCapture } from '../scripts/memory-concept-eval.ts';
import { calibrateFactConcepts, createMemoryFactConceptIndex, memoryFactPassages, startMemoryFactExtraction } from '../src/memory-fact-concepts.ts';
import type { FactExtractionAttempt, FactExtractionResult, FactExtractionRow, FactMemory } from '../src/memory-fact-concepts.ts';
import { fitEntityPairScorer } from '../src/memory-entity-resolution.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';
import type { LocalMemoryEmbeddingRequest, LocalMemoryEmbeddingResult } from '../src/local-memory-embedding.ts';

const KIND = 'SYNTHETIC_TEST_ONLY' as const, AS_OF = Date.parse('2026-11-05T00:00:00.000Z');
const floatVector = () => Array.from({ length: 384 }, (_, i) => i < 2 ? Math.SQRT1_2 : 0);
function memory(id: string, originalText = 'Note. Ada badge 42 likes tea.', patch: Partial<FactMemory> = {}): FactMemory {
  return { memoryId: id, revision: 1, rootEventRefs: [{ id: 'root-' + id, revision: 1 }], originalText, language: 'en',
    observedAt: Date.parse('2025-01-01T00:00:00Z'), validFrom: null, validTo: null, revoked: false, ...patch };
}
function row(m: FactMemory): FactExtractionRow {
  if (m.originalText.startsWith('Greeting')) return { memory: m, status: 'COMPLETE', reason: null, mentions: [], facts: [], claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' };
  const text = m.originalText, start = text.indexOf('Ada'), badge = text.indexOf('42'), value = text.indexOf('tea');
  return { memory: m, status: 'COMPLETE', reason: null, claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED',
    mentions: [{ id: 'subject', span: [start, start + 3], context: [start, text.length], kind: 'named', entityType: 'person',
      canonical: 'Ada', identity: { namespace: 'badge-id', value: '42', span: [badge, badge + 2] }, unresolved: false }],
    facts: [{ id: 'fact', span: [start, text.length], subject: 'subject', relation: 'likes',
      value: { kind: 'text', value: 'tea', unit: null, mention: null, span: [value, value + 3] }, polarity: 'positive', modality: 'asserted',
      time: { kind: 'unspecified', start: null, end: null, span: null }, unresolved: [] }] };
}
function roster(kind: ConceptRoster['cohort'], rows: readonly FactMemory[], family = kind + '-family'): ConceptRoster {
  return { cohort: kind, rows: rows.map(memory => ({ family: kind === 'formal' ? null : family, memory })) };
}
function ports(counters: { raw: number; e5: number } = { raw: 0, e5: 0 }) {
  return { raw: { generate: (input: Parameters<Parameters<typeof captureConceptsSynthetic>[0]['raw']['generate']>[0]) => {
    counters.raw++;
    const content = input.messages[1]!.content;
    assert.ok(typeof content === 'string');
    const prompt = JSON.parse(content) as { memories: { memoryId: string; originalText: string }[] };
    assert.deepEqual(Object.keys(prompt), ['memories']);
    for (const m of prompt.memories) assert.deepEqual(Object.keys(m), ['memoryId', 'originalText']);
    return Promise.resolve(JSON.stringify({ version: 1, memories: prompt.memories.map(m => {
      const r = row(memory(m.memoryId, m.originalText)); return { memoryId: m.memoryId, mentions: r.mentions, facts: r.facts };
    }) }));
  } }, encode: async (input: LocalMemoryEmbeddingRequest): Promise<LocalMemoryEmbeddingResult> => {
    counters.e5++; assert(input.candidates.length <= 4); assert(input.validateBeforeSend());
    return { query: floatVector(), candidates: input.candidates.map(c => ({ ref: c.ref, embedding: floatVector() })) };
  } };
}
function destination(label: string): string { return join(mkdtempSync(join(realpathSync(tmpdir()), 'concept-eval-' + label + '-')), 'capture'); }
async function captured(kind: ConceptRoster['cohort'], ids: string[], family = kind + '-family') {
  const result = await captureConceptsSynthetic({ kind: KIND, roster: roster(kind, ids.map(id => memory(id)), family), ...ports() });
  const pin = freezeConceptsSynthetic(destination(kind), result, AS_OF);
  return { result, pin, capture: loadConceptsSynthetic(pin, AS_OF) };
}
function ref(capture: FrozenConceptCapture, id: string, kind: 'atom' | 'mention'): ConceptTargetRef {
  const r = capture.batches.flatMap(b => b.extraction?.rows ?? []).find(r => r.memory.memoryId === id)!;
  const item = kind === 'atom' ? r.facts[0]! : r.mentions[0]!, p = memoryFactPassages([r])[kind === 'atom' ? 0 : r.facts.length]!;
  return { memoryId: id, revision: r.memory.revision, itemId: item.id, span: item.span, passageSha256: p.textSha256 };
}
function targets(fit: FrozenConceptCapture, cal: FrozenConceptCapture) {
  const ff = fit.roster.rows[0]!.family!, cf = cal.roster.rows[0]!.family!;
  return { version: 1, labelDeclarationSha256: '1'.repeat(64), selectionRuleSha256: '2'.repeat(64),
    fitCaptureIndexSha256: fit.indexSha256, calibrationCaptureIndexSha256: cal.indexSha256,
    fitFamilies: [ff], calibrationFamilies: [cf], entityPairs: {
      fit: [{ targetId: 'fit-pair', family: ff, left: ref(fit, fit.roster.rows[0]!.memory.memoryId, 'mention'),
        right: ref(fit, fit.roster.rows[1]!.memory.memoryId, 'mention'), sameEntity: true }],
      calibration: [{ targetId: 'cal-pair', family: cf, left: ref(cal, cal.roster.rows[0]!.memory.memoryId, 'mention'),
        right: ref(cal, cal.roster.rows[1]!.memory.memoryId, 'mention'), sameEntity: false }] },
    conceptCalibration: [{ targetId: 'concept', family: cf, query: ref(cal, cal.roster.rows[0]!.memory.memoryId, 'atom'),
      candidates: [{ concept: 'tea', ref: ref(cal, cal.roster.rows[1]!.memory.memoryId, 'atom') }], expectedConcept: null as string | null }] };
}
function publicRows() {
  return Array.from({ length: 2093 }, (_, i) => ({ memoryId: 'm-' + String(i).padStart(4, '0'), sourceEventId: 'event-' + i,
    lang: 'en', kind: 'fact', basis: 'self_report', statement: i < 2 ? 'Note. Ada badge 42 likes tea.' : 'Greeting ' + i,
    createdAt: '2025-01-01T00:00:00Z', validFrom: '2025-01-01', validTo: i === 0 ? '2025-02-01' : null, revoked: i >= 2033 }));
}

test('strict annual projection retains all 2033 nonrevoked memories and 509 batches, including expired/no-assertion/failure', async () => {
  const input = publicRows(), r = decodeConceptRoster([...input].reverse(), 'formal');
  assert.equal(r.rows.length, 2093); assert.equal(r.rows.filter(r => r.memory.revoked).length, 60);
  assert.equal(r.rows[0]!.memory.originalText, input[0]!.statement);
  assert.equal(r.rows[0]!.memory.validTo, Date.parse('2025-02-01')); assert.equal(r.rows[0]!.memory.revision, 1);
  assert.deepEqual(r.rows[0]!.memory.rootEventRefs, [{ id: 'event-0', revision: 1 }]);
  const counters = { raw: 0, e5: 0 }; let starts = 0, firstState = true;
  const result = await captureConceptsSynthetic({ kind: KIND, roster: r, ...ports(counters),
    start: input => {
      starts++;
      if (starts !== 2) return startMemoryFactExtraction(input);
      const failure: FactExtractionResult = { status: 'INCOMPLETE', reason: 'KNOWN_SYNTHETIC_FAILURE', tokenizer: KIND,
        inputTokens: null, outcome: 'NO_CALL', observation: null, rows: input.memories.map(memory => ({ memory,
          status: 'INCOMPLETE', reason: 'KNOWN_SYNTHETIC_FAILURE', facts: [], mentions: [], claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' })) };
      return { result: Promise.resolve(failure), originalRequest: () => null, readObservation: () => null };
    }, sinks: { progress: rows => { if (firstState) { firstState = false; assert(rows.every(r => r.status === 'NOT_RUN')); assert.equal(starts, 0); } }, batch: () => {} } });
  assert.equal(starts, 509); assert.equal(counters.raw, 508); assert.equal(result.batches.length, 509);
  assert.equal(result.outcomes.length, 2033); assert.equal(result.batches.at(-1)!.memoryIds.length, 1);
  const frozen = loadConceptsSynthetic(freezeConceptsSynthetic(destination('full'), result, AS_OF), AS_OF);
  const derived = deriveConceptsSynthetic({ kind: KIND, evaluation: frozen });
  assert.equal(derived.denominator, 2033); assert.equal(new Set(derived.predictions.map(r => r.memoryId)).size, 2033);
  assert.equal(derived.predictions[0]!.concepts.length, 1); assert.deepEqual(derived.outcomes[0]!.core.activeConcepts, []);
  assert.equal(derived.outcomes[2]!.status, 'NO_ASSERTION'); assert.equal(derived.outcomes[4]!.status, 'INCOMPLETE');
  assert.deepEqual(derived.predictions[4]!.concepts, []); assert.equal(derived.status, 'PARTIAL');
  assert.throws(() => decodeConceptRoster(input.slice(1), 'formal'), /FORMAL_COVERAGE/);
  assert.throws(() => decodeConceptRoster([{ ...input[0], gold: 'forbidden' }, ...input.slice(1)], 'formal'), /FIELDS/);
});

test('UNKNOWN and late Raw settlement never retry, promote, or run remaining batches', async () => {
  let resolveRaw!: (text: string) => void, calls = 0, attempts: FactExtractionAttempt[] = [];
  const original = new Promise<string>(resolve => { resolveRaw = resolve; });
  const r = roster('holdout', Array.from({ length: 6 }, (_, i) => memory('u' + i)));
  const result = await captureConceptsSynthetic({ kind: KIND, roster: r, raw: { generate: () => { calls++; return original; } },
    encode: ports().encode, timeoutMs: 5, observationMs: 0, onAttempt: a => { attempts.push(a); assert.equal(a.originalRequest(), original); } });
  assert.equal(calls, 1); assert.equal(result.batches[0]!.localRawSettlement, 'PENDING');
  assert(result.outcomes.slice(0, 4).every(o => o.status === 'UNKNOWN')); assert(result.outcomes.slice(4).every(o => o.status === 'NOT_RUN'));
  const frozen = JSON.stringify(result); resolveRaw('{"version":1,"memories":[]}'); await original; await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(JSON.stringify(result), frozen); assert.equal(calls, 1); assert.equal(attempts.length, 1);
  const captured = loadConceptsSynthetic(freezeConceptsSynthetic(destination('unknown'), result, AS_OF), AS_OF);
  const derived = deriveConceptsSynthetic({ kind: KIND, evaluation: captured });
  assert(derived.predictions.every(p => p.concepts.length === 0)); assert.equal(derived.outcomes[0]!.status, 'UNKNOWN');
});

test('failed initial or in-flight persistence stops before new provider calls', async () => {
  for (const failAt of [1, 2, 3]) {
    const counts = { raw: 0, e5: 0 }; let saves = 0;
    await assert.rejects(captureConceptsSynthetic({ kind: KIND, roster: roster('holdout', Array.from({ length: 8 }, (_, i) => memory('w' + i))),
      ...ports(counts), sinks: { progress: () => { if (++saves === failAt) throw new Error('synthetic disk failure'); }, batch: () => {} } }), /synthetic disk failure/);
    assert.equal(counts.raw, failAt === 3 ? 1 : 0);
  }
});

test('encoding UNKNOWN preserves prior batches and does not publish late vectors', async () => {
  let complete!: (value: LocalMemoryEmbeddingResult) => void, calls = 0;
  const normal = ports(), r = roster('holdout', Array.from({ length: 9 }, (_, i) => memory('z' + i)));
  const result = await captureConceptsSynthetic({ kind: KIND, roster: r, raw: normal.raw, timeoutMs: 100, observationMs: 0,
    encode: request => { calls++; if (calls <= 2) return normal.encode(request);
      return new Promise<LocalMemoryEmbeddingResult>(done => { complete = done; }); } });
  assert.equal(result.batches[0]!.status, 'COMPLETE'); assert.equal(result.batches[1]!.status, 'UNKNOWN');
  assert.equal(result.outcomes[8]!.status, 'NOT_RUN'); assert.equal(calls, 3);
  const frozen = JSON.stringify(result); complete({ query: floatVector(), candidates: [] }); await new Promise<void>(done => setImmediate(done));
  assert.equal(JSON.stringify(result), frozen); assert.equal(calls, 3);
});
test('floating-point capture disk roundtrip rebuilds real handles with zero Raw/E5 calls and exactly one upsert', async () => {
  const counts = { raw: 0, e5: 0 };
  const result = await captureConceptsSynthetic({ kind: KIND, roster: roster('holdout', [memory('eval-a')]), ...ports(counts) });
  const evaluation = loadConceptsSynthetic(freezeConceptsSynthetic(destination('float'), result, AS_OF), AS_OF);
  assert.equal(evaluation.batches[0]!.encoding!.vectors[0]!.embedding384[0], Math.SQRT1_2);
  assert.equal(evaluation.batches[0]!.encoding!.vectors[0]!.provenance, KIND);
  const fit = (await captured('fit', ['fit-a', 'fit-b'])).capture;
  const calibration = (await captured('calibration', ['cal-a', 'cal-b'])).capture;
  const supplied = targets(fit, calibration), before = { ...counts };
  let fits = 0, calibrates = 0, indexes = 0, upserts = 0;
  const derived = deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration, targets: supplied, factories: {
    fit: input => { fits++; assert.equal(input.fit.length, 1); assert.equal(input.calibration.length, 1);
      const point = input.fit[0]!.left;
      assert.equal(point.start, 0); assert.equal(point.end, 3); assert.deepEqual(point.identity!.span, [10, 12]);
      assert.equal(point.context.slice(...point.identity!.span), '42'); return fitEntityPairScorer(input); },
    calibrate: input => { calibrates++; assert.equal(input.devSamples.length, 1); return calibrateFactConcepts(input); },
    index: config => { indexes++; const index = createMemoryFactConceptIndex(config); return { ...index,
      upsert: input => { upserts++; assert.equal(input.rows.length, 1); assert.equal(input.rows[0]!.memory.memoryId, 'eval-a'); return index.upsert(input); },
      snapshot: () => { throw new Error('consumer must not rebuild'); } }; }
  } });
  assert.deepEqual(counts, before); assert.deepEqual([fits, calibrates, indexes, upserts], [1, 1, 1, 1]);
  assert.equal(derived.targetCoverage.total, 3); assert.equal(derived.targetCoverage.matched, 3);
  assert.equal(derived.snapshot.semanticStatus, 'LOCAL_UNCALIBRATED');
  assert.equal(derived.entityCoverage, 'TOP8_COMPLETE_LINK_NOT_GLOBAL'); assert.equal(derived.calibrationCandidates, 'SINGLE_BOUND_ATOMS_NOT_CENTROIDS');
});

test('missing targets invoke both original factories with explicit empty inputs and stay uncalibrated', async () => {
  const evaluation = (await captured('holdout', ['plain'])).capture;
  let fitSeen = false, calSeen = false;
  const result = deriveConceptsSynthetic({ kind: KIND, evaluation, factories: {
    fit: input => { fitSeen = true; assert.deepEqual(input.fit, []); assert.deepEqual(input.calibration, []); return fitEntityPairScorer(input); },
    calibrate: input => { calSeen = true; assert.deepEqual(input.devSamples, []); return calibrateFactConcepts(input); }
  } });
  assert(fitSeen && calSeen); assert.equal(result.snapshot.semanticStatus, 'LOCAL_UNCALIBRATED'); assert.equal(result.targetCoverage.total, 0);
});

test('unmatched target/candidate stays in total coverage and does not become a negative or a smaller candidate list', async () => {
  const evaluation = (await captured('holdout', ['ev'])).capture, fit = (await captured('fit', ['fa', 'fb'])).capture;
  const calibration = (await captured('calibration', ['ca', 'cb'])).capture;
  const t = targets(fit, calibration);
  t.entityPairs.fit[0]!.right = { ...t.entityPairs.fit[0]!.right, itemId: 'missing' };
  t.conceptCalibration[0]!.candidates.push({ concept: 'missing-candidate', ref: { ...t.conceptCalibration[0]!.query, memoryId: 'not-captured' } });
  let pairs = -1, samples = -1;
  const result = deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration, targets: t, factories: {
    fit: input => { pairs = input.fit.length; return fitEntityPairScorer(input); },
    calibrate: input => { samples = input.devSamples.length; return calibrateFactConcepts(input); }
  } });
  assert.equal(pairs, 0); assert.equal(samples, 0); assert.equal(result.targetCoverage.total, 3);
  assert.equal(result.targetCoverage.matched, 1); assert.equal(result.targetCoverage.unmatched, 2); assert.equal(result.status, 'PARTIAL');
  assert.deepEqual(result.targetCoverage.rows.filter(r => r.status === 'UNMATCHED').map(r => r.targetId), ['fit-pair', 'concept']);
  const mismatched = targets(fit, calibration); mismatched.fitCaptureIndexSha256 = 'f'.repeat(64);
  assert.throws(() => deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration, targets: mismatched }), /TARGET_CAPTURE_HASH/);
  const wrongSpan = targets(fit, calibration); wrongSpan.entityPairs.fit[0]!.right = { ...wrongSpan.entityPairs.fit[0]!.right, span: [0, 3] };
  const spanResult = deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration, targets: wrongSpan });
  assert.equal(spanResult.targetCoverage.rows[0]!.status, 'UNMATCHED');
});

test('target family leakage, wrong membership, caps and duplicate/conflicting labels are rejected without truncation', async () => {
  const evaluation = (await captured('holdout', ['ee'])).capture, fit = (await captured('fit', ['ff1', 'ff2'])).capture;
  const calibration = (await captured('calibration', ['cc1', 'cc2'])).capture;
  const original = targets(fit, calibration);
  const overflowPairs = structuredClone(original); overflowPairs.entityPairs.fit = Array.from({ length: 4097 }, () => original.entityPairs.fit[0]!);
  assert.throws(() => decodeConceptTargets(overflowPairs), /TARGET_CAP/);
  const overflowSamples = structuredClone(original); overflowSamples.conceptCalibration = Array.from({ length: 257 }, () => original.conceptCalibration[0]!);
  assert.throws(() => decodeConceptTargets(overflowSamples), /TARGET_CAP/);
  const overflowCandidates = structuredClone(original); overflowCandidates.conceptCalibration[0]!.candidates = Array.from({ length: 129 }, () => original.conceptCalibration[0]!.candidates[0]!);
  assert.throws(() => decodeConceptTargets(overflowCandidates), /CANDIDATE_CAP/);
  for (const sameEntity of [true, false]) {
    const duplicate = structuredClone(original), pair = duplicate.entityPairs.fit[0]!;
    duplicate.entityPairs.fit.push({ ...pair, targetId: 'reverse', left: pair.right, right: pair.left, sameEntity });
    assert.throws(() => decodeConceptTargets(duplicate), /DUPLICATE_OR_CONFLICTING_PAIR/);
  }
  const duplicateQuery = structuredClone(original); duplicateQuery.conceptCalibration.push({ ...duplicateQuery.conceptCalibration[0]!, targetId: 'duplicate-query' });
  assert.throws(() => decodeConceptTargets(duplicateQuery), /DUPLICATE_QUERY/);
  const duplicateConcept = structuredClone(original); duplicateConcept.conceptCalibration[0]!.candidates.push(duplicateConcept.conceptCalibration[0]!.candidates[0]!);
  assert.throws(() => decodeConceptTargets(duplicateConcept), /DUPLICATE_CONCEPT/);
  const leaked = structuredClone(original); leaked.calibrationFamilies = [...leaked.fitFamilies];
  assert.throws(() => decodeConceptTargets(leaked), /FAMILY_LEAK/);
  const wrongFamily = structuredClone(original); wrongFamily.entityPairs.fit[0]!.family = 'not-in-fit';
  assert.throws(() => deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration, targets: wrongFamily }), /TARGET_FAMILY/);
  const leakedCapture = { ...calibration, roster: { ...calibration.roster,
    rows: calibration.roster.rows.map(r => ({ ...r, family: fit.roster.rows[0]!.family })) } };
  assert.throws(() => deriveConceptsSynthetic({ kind: KIND, evaluation, fit, calibration: leakedCapture }), /FAMILY_LEAK/);
  const labelAbsent = structuredClone(original) as any; delete labelAbsent.entityPairs.fit[0].sameEntity;
  assert.throws(() => decodeConceptTargets(labelAbsent), /FIELDS/);
});

function mutateBatch(pin: ConceptFilePin, mutation: (batch: any) => void): ConceptFilePin {
  const root = dirname(pin.path), index = JSON.parse(readFileSync(pin.path, 'utf8')) as any;
  const path = join(root, index.batches[0].path), batch = JSON.parse(readFileSync(path, 'utf8')) as any; mutation(batch);
  const data = JSON.stringify(batch) + '\n'; writeFileSync(path, data); index.batches[0].sha256 = conceptEvalSha256(data);
  const indexBytes = JSON.stringify(index) + '\n'; writeFileSync(pin.path, indexBytes); return { path: pin.path, sha256: conceptEvalSha256(indexBytes) };
}
test('hash chain rejects changed frozen bytes; recomputed pins still cannot bless old sentence, query, or unbound vectors', async () => {
  const source = await captureConceptsSynthetic({ kind: KIND, roster: roster('holdout', [memory('sha')]), ...ports() });
  const altered = freezeConceptsSynthetic(destination('sha'), source, AS_OF), path = join(dirname(altered.path), 'batch-0000.json');
  writeFileSync(path, readFileSync(path, 'utf8') + ' ');
  assert.throws(() => loadConceptsSynthetic(altered, AS_OF), /FILE_HASH/);
  for (const [label, mutate] of [
    ['sentence', (b: any) => { b.encoding.vectors[0].id = 'm:sha'; }],
    ['query', (b: any) => { b.encoding.vectors[0].kind = 'query'; }],
    ['hash', (b: any) => { b.encoding.vectors[0].textSha256 = 'f'.repeat(64); }],
    ['other-model', (b: any) => { b.encoding.vectors[0].modelId = 'old-sentence-encoder'; }],
    ['native-lie', (b: any) => { b.encoding.vectors[0].provenance = 'NATIVE_E5'; }],
    ['coverage', (b: any) => { b.memoryIds[0] = 'other'; }]
  ] as const) {
    const fresh = freezeConceptsSynthetic(destination(label), source, AS_OF), changed = mutateBatch(fresh, mutate);
    assert.throws(() => loadConceptsSynthetic(changed, AS_OF), /VECTOR_COVERAGE|VECTOR_BINDING|NATIVE_PROVENANCE|BATCH_MAPPING/);
  }
  const badIndex = freezeConceptsSynthetic(destination('mode'), source, AS_OF);
  const index = JSON.parse(readFileSync(badIndex.path, 'utf8')) as any; index.mode = 'E5';
  const bytes = JSON.stringify(index) + '\n'; writeFileSync(badIndex.path, bytes);
  assert.throws(() => loadConceptsSynthetic({ path: badIndex.path, sha256: conceptEvalSha256(bytes) }, AS_OF), /CAPTURE_ADMISSION/);
  assert.throws(() => freezeConceptsSynthetic(dirname(badIndex.path), source, AS_OF), /OUTPUT_EXISTS/);
});

test('partial original core concepts stay in outcomes while prediction is the required empty placeholder', async () => {
  const evaluation = (await captured('holdout', ['partial'])).capture;
  const result = deriveConceptsSynthetic({ kind: KIND, evaluation, factories: { index: config => {
    const original = createMemoryFactConceptIndex(config); return { ...original, upsert: input => {
      const snapshot = original.upsert(input); return { ...snapshot, status: 'INCOMPLETE' as const, rows: snapshot.rows.map(r => ({ ...r, status: 'INCOMPLETE' as const, reason: 'SYNTHETIC_BLOCK_FAILURE' })) };
    } };
  } } });
  assert.equal(result.outcomes[0]!.core.concepts.length, 1); assert.deepEqual(result.predictions[0]!.concepts, []);
  assert.equal(result.status, 'PARTIAL'); assert.match(result.outcomes[0]!.predictionMeaning, /NOT_NO_ASSERTION/);
});

function nativeConfig() {
  const root = join(tmpdir(), 'explicit-owner-paths');
  return { format: 'memory-concept-capture-config-v1', owner: { ownerRunId: 'owner-run', operatorId: 'owner',
    qualification: 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION', backend: { host: '127.0.0.1', runtimeId: 'vllm-0.31', device: 'owner-device',
      modelId: STUDENT_TARGET.repo, modelRevision: STUDENT_TARGET.revision } }, source: { commit: 'a'.repeat(40) },
    runtime: { node: process.versions.node, platform: process.platform, arch: process.arch, hostname: 'explicit-owner-host', tempDir: root },
    cohort: 'formal', input: { path: join(root, 'public.jsonl'), sha256: 'b'.repeat(64) }, asOf: AS_OF,
    raw: { endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'nemotron-3.5-super', protocol: 'openai-chat-completions',
      responseProfile: 'vllm-0.31-final-v1', requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 },
      maxRequestBytes: 131072, maxResponseBytes: 65536, maxFinalBytes: 16384, maxTokens: 4096 }, apiKeyEnv: null,
    tokenizer: { pythonPath: join(root, 'python.exe'), pythonSha256: 'c'.repeat(64), assetRoot: join(root, 'tokenizer'), ...TEACHER_TOKENIZER_ASSETS,
      runtime: { python: '3.12.0', tokenizers: '0.22.0', jinja2: '3.1.6', markupsafe: '3.0.3' } },
    embedding: { pythonPath: join(root, 'python.exe'), pythonSha256: 'c'.repeat(64), workerPath: join(root, 'worker.py'), workerSha256: 'd'.repeat(64),
      modelDir: join(root, 'model'), manifestPath: join(root, 'manifest.json'), manifestSha256: 'e'.repeat(64), device: 'cpu',
      runtime: { python: '3.12.0', system: 'owner-system', machine: 'owner-machine', torch: '2.5.0', transformers: '4.56.0', tokenizers: '0.22.0',
        safetensors: '0.6.0', torchCuda: null, torchThreads: 1, torchInteropThreads: 1 } }, budget: { ...CONCEPT_EVAL_BUDGET } };
}
test('production config has no synthetic or alternate recipe entry and all bindings must be explicit', () => {
  assert.equal(decodeConceptCaptureConfig(nativeConfig()).raw.maxRequestBytes, 131072);
  assert.throws(() => decodeConceptCaptureConfig({ ...nativeConfig(), mode: KIND }), /FIELDS/);
  const fake = nativeConfig() as any; fake.tokenizer.kind = KIND;
  assert.throws(() => decodeConceptCaptureConfig(fake), /FIELDS/);
  const noAsOf = nativeConfig() as any; delete noAsOf.asOf;
  assert.throws(() => decodeConceptCaptureConfig(noAsOf), /FIELDS/);
  const wrongModel = nativeConfig(); wrongModel.raw.model = 'alternate';
  assert.throws(() => decodeConceptCaptureConfig(wrongModel), /RAW_RECIPE/);
  const wrongHost = nativeConfig(); wrongHost.owner.backend.host = 'different-host';
  assert.throws(() => decodeConceptCaptureConfig(wrongHost), /ENDPOINT_HOST/);
  const arbitraryKey = nativeConfig() as any; arbitraryKey.apiKeyEnv = 'ANY_SECRET';
  assert.throws(() => decodeConceptCaptureConfig(arbitraryKey), /API_KEY_ENV/);
});

test('development inputs require the frozen native closed shape and complete family denominator', () => {
  const input = Array.from({ length: 288 }, (_, i) => ({ family: 'family-' + Math.floor(i / 12), memory: memory('dev-' + String(i).padStart(3, '0')) }));
  const decoded = decodeConceptRoster(input, 'fit'); assert.equal(decoded.rows.length, 288);
  assert.throws(() => decodeConceptRoster(input.slice(1), 'fit'), /DEV_COVERAGE/);
  assert.throws(() => decodeConceptRoster(input.map(r => ({ ...r, family: 'one-family' })), 'fit'), /DEV_COVERAGE/);
  assert.throws(() => decodeConceptRoster([{ ...input[0], label: 'private-target' }, ...input.slice(1)], 'fit'), /FIELDS/);
});

test('a failed batch-file write stops before the next extraction and preserves the last in-flight outcomes', async () => {
  const counts = { raw: 0, e5: 0 }; let latest: readonly { status: string }[] = [];
  await assert.rejects(captureConceptsSynthetic({ kind: KIND, roster: roster('holdout', Array.from({ length: 8 }, (_, i) => memory('io' + i))),
    ...ports(counts), sinks: { progress: rows => { latest = rows; }, batch: () => { throw new Error('synthetic batch persistence failure'); } } }), /batch persistence failure/);
  assert.equal(counts.raw, 1); assert(latest.slice(0, 4).every(r => r.status === 'UNKNOWN')); assert(latest.slice(4).every(r => r.status === 'NOT_RUN'));
});

function syntheticArtifactManifest(unit = 'SyntheticA') {
  const prefix = 'embedding/batch-0000/local-encode-' + unit;
  const names = ['INDEX.json', 'input.jsonl', 'result.json', 'output/INDEX.json', 'output/report.json', 'output/embeddings.jsonl'];
  // Opaque synthetic bytes only: this is not a native E5 run, report or model receipt.
  const data = new Map(names.map(name => [prefix + '/' + name, Buffer.from('SYNTHETIC_TEST_ONLY:' + unit + ':' + name)]));
  const evidence = [...data].map(([path, bytes]) => ({ path, sha256: conceptEvalSha256(bytes) }));
  return { prefix, data, evidence };
}

test('synthetic artifact manifest requires each exact six-file unit and consumes one verified byte snapshot', () => {
  const a = syntheticArtifactManifest('SyntheticA'), b = syntheticArtifactManifest('SyntheticB');
  const data = new Map([...a.data, ...b.data]), evidence = [...a.evidence, ...b.evidence], reads = new Map<string, number>();
  const verified = inspectConceptArtifactManifestSynthetic({ kind: KIND, batchNumber: 0, passageCount: 8, evidence, read: path => {
    reads.set(path, (reads.get(path) ?? 0) + 1); assert.equal(reads.get(path), 1, 'Each pinned file is read once');
    return data.get(path)!;
  } });
  assert.equal(verified.kind, KIND); assert.deepEqual(verified.units, [a.prefix, b.prefix]); assert.equal(verified.data.size, 12);
  for (const bytes of data.values()) bytes.fill(0); // Later source changes cannot replace the SHA-checked captured bytes.
  for (const pin of evidence) assert.equal(conceptEvalSha256(verified.data.get(pin.path)!), pin.sha256);
  assert.equal(reads.size, 12); assert([...reads.values()].every(count => count === 1));
});

test('synthetic wrong-manifest rejects omitted report and equal-count orphan pin before consuming bytes', () => {
  const a = syntheticArtifactManifest(), report = a.prefix + '/output/report.json';
  const missingReport = a.evidence.filter(pin => pin.path !== report);
  const replacementPath = 'embedding/batch-0000/local-encode-SyntheticOrphan/input.jsonl';
  const replacementBytes = Buffer.from('SYNTHETIC_TEST_ONLY:orphan-input');
  const substituted = [...missingReport, { path: replacementPath, sha256: conceptEvalSha256(replacementBytes) }];
  assert.equal(substituted.length, a.evidence.length); // Same total count, all unique legal paths: the old check admitted this.
  const data = new Map([...a.data, [replacementPath, replacementBytes] as const]);
  for (const evidence of [missingReport, substituted]) {
    let reads = 0;
    assert.throws(() => inspectConceptArtifactManifestSynthetic({ kind: KIND, batchNumber: 0, passageCount: 4, evidence,
      read: path => { reads++; return data.get(path)!; } }), /ARTIFACT_UNIT_FILES|ARTIFACT_COVERAGE/);
    assert.equal(reads, 0);
  }
  const badBytes = new Map(a.data); badBytes.set(report, Buffer.from('SYNTHETIC_TEST_ONLY:changed-report'));
  assert.throws(() => inspectConceptArtifactManifestSynthetic({ kind: KIND, batchNumber: 0, passageCount: 4, evidence: a.evidence,
    read: path => badBytes.get(path)! }), /FILE_HASH/);
});

test('metadata preserves full 2093 roster including revoked, historical, no-assertion and NOT_RUN rows', async () => {
  const input = decodeConceptRoster(publicRows(), 'formal'), controller = new AbortController(), calls = { raw: 0, e5: 0 };
  const source = await captureConceptsSynthetic({ kind: KIND, roster: input, signal: controller.signal, ...ports(calls),
    sinks: { progress: () => {}, batch: () => controller.abort() } }); // One finite synthetic batch; the rest remain NOT_RUN.
  assert.equal(source.batches.length, 1); assert.equal(source.batches[0]!.status, 'COMPLETE'); assert.equal(calls.raw, 1);
  const pin = freezeConceptsSynthetic(destination('metadata-roster'), source, AS_OF), before = { ...calls };
  const metadata = readConceptCaptureMetadataSynthetic(pin, AS_OF);
  assert.deepEqual(calls, before); assert.equal(metadata.mode, KIND); assert.equal(metadata.indexSha256, pin.sha256);
  assert.deepEqual(Object.keys(metadata), ['indexSha256', 'mode', 'cohort', 'asOf', 'sourceCommit', 'roster', 'outcomes', 'rows']);
  assert.equal(metadata.rows.length, 2093); assert.equal(metadata.roster.rows.length, 2093); assert.equal(metadata.outcomes.length, 2033);
  assert.deepEqual(metadata.rows.map(r => [r.memoryId, r.revision]), input.rows.map(r => [r.memory.memoryId, r.memory.revision]));
  assert.deepEqual(metadata.outcomes, source.outcomes); assert.equal(metadata.roster.rows[0]!.memory.validTo, Date.parse('2025-02-01'));
  const original = source.batches[0]!.extraction!.rows[0]!;
  assert.deepEqual(metadata.rows[0]!.facts, original.facts.map(f => ({ id: f.id, span: f.span })));
  assert.deepEqual(metadata.rows[0]!.mentions, original.mentions.map(m => ({ id: m.id, span: m.span, context: m.context })));
  assert.deepEqual(metadata.rows[2]!.facts, []); assert.equal(metadata.outcomes[4]!.status, 'NOT_RUN');
  assert(metadata.rows.slice(4).every(r => r.facts.length === 0 && r.mentions.length === 0));
  assert.equal(metadata.roster.rows.filter(r => r.memory.revoked).length, 60);
  assert(metadata.rows.slice(2033).every(r => !metadata.outcomes.some(o => o.memoryId === r.memoryId)));
  for (const r of metadata.rows) {
    assert.deepEqual(Object.keys(r), ['memoryId', 'revision', 'facts', 'mentions']);
    r.facts.forEach(f => assert.deepEqual(Object.keys(f), ['id', 'span']));
    r.mentions.forEach(m => assert.deepEqual(Object.keys(m), ['id', 'span', 'context']));
  }
  const forbidden = new Set(['batches', 'vectors', 'canonical', 'relation', 'value', 'identity', 'unresolved', 'entityType', 'extraction', 'encoding']);
  const inspect = (value: unknown): void => {
    if (value !== null && typeof value === 'object') for (const [key, child] of Object.entries(value)) { assert(!forbidden.has(key), key); inspect(child); }
  };
  inspect(metadata);
});

test('metadata never promotes complete extraction from encoding failure or an incomplete/UNKNOWN batch', async () => {
  const input = roster('holdout', [memory('partial-a'), memory('partial-b')]);
  const base = await captureConceptsSynthetic({ kind: KIND, roster: input, ...ports() });
  for (const status of ['INCOMPLETE', 'UNKNOWN'] as const) {
    const reason = 'SYNTHETIC_METADATA_BATCH_FAILURE';
    const partial: ConceptCaptureResult = { ...base, status: 'PARTIAL', batches: base.batches.map(b => ({ ...b, status, reason })),
      outcomes: base.outcomes.map(o => ({ ...o, status, reason })) };
    assert.equal(partial.batches[0]!.extraction!.status, 'COMPLETE'); assert.equal(partial.batches[0]!.encoding!.status, 'COMPLETE');
    const metadata = readConceptCaptureMetadataSynthetic(freezeConceptsSynthetic(destination('metadata-' + status), partial, AS_OF), AS_OF);
    assert(metadata.rows.every(r => r.facts.length === 0 && r.mentions.length === 0)); assert(metadata.outcomes.every(o => o.status === status));
  }
  const failedEncoding = await captureConceptsSynthetic({ kind: KIND, roster: input, raw: ports().raw,
    encode: async () => { throw new Error('SYNTHETIC_METADATA_ENCODING_FAILURE'); } });
  assert.equal(failedEncoding.batches[0]!.extraction!.status, 'COMPLETE'); assert.equal(failedEncoding.batches[0]!.encoding!.status, 'INCOMPLETE');
  const metadata = readConceptCaptureMetadataSynthetic(freezeConceptsSynthetic(destination('metadata-encoding'), failedEncoding, AS_OF), AS_OF);
  assert(metadata.rows.every(r => r.facts.length === 0 && r.mentions.length === 0));
});

test('metadata copies and deeply freezes the entire projection, with independent repeated reads', async () => {
  const fixture = await captured('holdout', ['immutable']);
  const first = readConceptCaptureMetadataSynthetic(fixture.pin, AS_OF), second = readConceptCaptureMetadataSynthetic(fixture.pin, AS_OF);
  const checkFrozen = (value: unknown): void => {
    if (value !== null && typeof value === 'object') { assert(Object.isFrozen(value)); Object.values(value).forEach(checkFrozen); }
  };
  checkFrozen(first); checkFrozen(second); assert.deepEqual(first, second);
  assert.notStrictEqual(first.roster, fixture.result.roster); assert.notStrictEqual(first.outcomes, fixture.result.outcomes);
  assert.notStrictEqual(first.roster.rows[0]!.memory, second.roster.rows[0]!.memory);
  assert.notStrictEqual(first.rows[0]!.facts[0]!.span, second.rows[0]!.facts[0]!.span);
  assert.notStrictEqual(first.rows[0]!.mentions[0]!.context, fixture.result.batches[0]!.extraction!.rows[0]!.mentions[0]!.context);
  assert.throws(() => Object.assign(first.rows[0]!.facts[0]!.span, { 0: 99 }), TypeError);
  assert.throws(() => Object.assign(first.rows[0]!.mentions[0]!.context, { 0: 99 }), TypeError);
  assert.throws(() => Object.assign(first.roster.rows[0]!.memory.rootEventRefs[0]!, { revision: 99 }), TypeError);
  assert.throws(() => Object.assign(first.outcomes[0]!, { status: 'UNKNOWN' }), TypeError);
  assert.deepEqual(readConceptCaptureMetadataSynthetic(fixture.pin, AS_OF), second);
});

test('metadata retains original pin/asOf/mode admission and rejects stale consumer self-hash without native acceptance', async () => {
  const fixture = await captured('holdout', ['admission']);
  assert.throws(() => readConceptCaptureMetadataSynthetic({ ...fixture.pin, sha256: 'f'.repeat(64) }, AS_OF), /FILE_HASH/);
  assert.throws(() => readConceptCaptureMetadataSynthetic(fixture.pin, AS_OF + 1), /CAPTURE_ADMISSION/);
  assert.throws(() => readConceptCaptureMetadata({ pin: fixture.pin, sourceCommit: '0'.repeat(40), asOf: AS_OF }), /CAPTURE_ADMISSION/);
  const wrongMode = freezeConceptsSynthetic(destination('metadata-mode'), fixture.result, AS_OF);
  const changedMode = JSON.parse(readFileSync(wrongMode.path, 'utf8')) as Record<string, unknown>; changedMode.mode = 'E5';
  const modeBytes = JSON.stringify(changedMode) + '\n'; writeFileSync(wrongMode.path, modeBytes);
  assert.throws(() => readConceptCaptureMetadataSynthetic({ path: wrongMode.path, sha256: conceptEvalSha256(modeBytes) }, AS_OF), /CAPTURE_ADMISSION/);

  // Deliberately INVALID admission fixture only: no native capture/model execution, and no native positive result is asserted.
  const stale = freezeConceptsSynthetic(destination('metadata-stale-source'), fixture.result, AS_OF);
  const rejected = JSON.parse(readFileSync(stale.path, 'utf8')) as Record<string, unknown>, config = nativeConfig(); config.cohort = 'holdout';
  const names = ['scripts/memory-concept-eval.ts', 'src/memory-fact-concepts.ts', 'src/memory-entity-resolution.ts',
    'src/memory-concept-core.ts', 'src/raw-text-http.ts', 'src/local-memory-embedding.ts', 'scripts/cognitive-eval.ts', 'scripts/memory-embedding-worker.py'];
  const sourceFiles = Object.fromEntries(names.map(path => [path, conceptEvalSha256(readFileSync(new URL('../' + path, import.meta.url)))]));
  const previousConsumerSha256 = '2e01a8c276bbb00bdde28f3db98a31dcde943d34ce1e3d37623a16358813a8ef';
  assert.notEqual(sourceFiles['scripts/memory-concept-eval.ts'], previousConsumerSha256);
  sourceFiles['scripts/memory-concept-eval.ts'] = previousConsumerSha256;
  Object.assign(rejected, { mode: 'E5', qualification: 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION', config,
    configSha256: conceptEvalSha256(JSON.stringify(config)), sourceFiles });
  const staleBytes = JSON.stringify(rejected) + '\n'; writeFileSync(stale.path, staleBytes);
  const pin = { path: stale.path, sha256: conceptEvalSha256(staleBytes) };
  assert.throws(() => readConceptCaptureMetadata({ pin, sourceCommit: 'b'.repeat(40), asOf: AS_OF }), /CAPTURE_SOURCE/);
  assert.throws(() => readConceptCaptureMetadata({ pin, sourceCommit: config.source.commit, asOf: AS_OF }), /CAPTURE_SOURCE_HASH/);
});


test('anchored derive option is explicit closed and absent config bytes preserve the original shape', () => {
  const c = nativeConfig(), pin = c.input;
  const plain = { format: 'memory-concept-derive-config-v1', ownerRunId: 'synthetic-derive', source: c.source,
    runtime: c.runtime, asOf: c.asOf, evaluation: pin, fit: null, calibration: null, targets: null, namespace: 'synthetic' };
  const before = decodeConceptDeriveConfig(plain);
  for (const entityMetric of ['fitted', 'identity-ablation'] as const) {
    const decoded = decodeConceptDeriveConfig({ ...plain, entityAlgorithm: 'anchored-diagonal-v1', entityMetric });
    assert.equal(decoded.entityAlgorithm, 'anchored-diagonal-v1'); assert.equal(decoded.entityMetric, entityMetric);
    const { entityAlgorithm: _a, entityMetric: _m, ...rest } = decoded;
    assert.equal(JSON.stringify(rest), JSON.stringify(before));
  }
  assert.throws(() => decodeConceptDeriveConfig({ ...plain, entityMetric: 'fitted' }), /ENTITY_ALGORITHM/);
  for (const entityAlgorithm of [undefined, null, 'unknown'])
    assert.throws(() => decodeConceptDeriveConfig({ ...plain, entityAlgorithm }), /ENTITY_ALGORITHM/);
  assert.throws(() => decodeConceptDeriveConfig({ ...plain, entityAlgorithm: 'anchored-diagonal-v1', entityMetric: 'arbitrary' }), /ENTITY_METRIC/);
});

test('anchored original derive feeds stable assignments into fact index without new Raw or E5 and retains all rows', async () => {
  const counts = { raw: 0, e5: 0 };
  const captured = await captureConceptsSynthetic({ kind: KIND, roster: roster('holdout', [memory('a'), memory('b'),
    memory('greeting', 'Greeting from independent synthetic example.')]), ...ports(counts) });
  const evaluation = loadConceptsSynthetic(freezeConceptsSynthetic(destination('anchored'), captured, AS_OF), AS_OF);
  const before = { ...counts };
  const derived = deriveConceptsSynthetic({ kind: KIND, evaluation, entityAlgorithm: 'anchored-diagonal-v1' });
  assert.deepEqual(counts, before); assert.equal(derived.denominator, 3); assert.equal(derived.outcomes.length, 3);
  assert.equal(derived.entityCoverage, 'ANCHORED_MULTI_FRAGMENT'); assert.equal(derived.entityScorer.version, 2);
  assert.equal(derived.snapshot.semanticStatus, 'LOCAL_UNCALIBRATED');
  assert.deepEqual(derived.snapshot.rows[0]!.entities, derived.snapshot.rows[1]!.entities);
  assert.ok(derived.snapshot.rows[0]!.concepts.length > 0);
  assert.equal(derived.outcomes[2]!.status, 'NO_ASSERTION'); assert.deepEqual(derived.predictions[2]!.concepts, []);
});
