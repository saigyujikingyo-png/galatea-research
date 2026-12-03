import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { fitRetrieval, loadRetrievalVectorBank, prepareRetrieval, rankRetrieval, retrievalEmbeddingInput } from '../scripts/memory-retrieval-eval.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery, RetrievalLabelProjection, RetrievalVectorBank } from '../scripts/memory-retrieval-eval.ts';

// Developer numerical/mechanism fixtures only. No formal queries, labels, model or sealed data.
const hash = (value: string | Buffer) => createHash('sha256').update(value).digest('hex');
const pin = hash('synthetic pin'), snapshot = '2026-12-29T00:00:00.000Z';
const inputs = { memoriesSha256: pin, queriesSha256: pin };
const axis = (n: number) => Array.from({ length: 384 }, (_, i) => i === n ? 1 : 0);
const memory = (memoryId: string, statement: string, patch: Partial<PublicMemory> = {}): PublicMemory => ({
  memoryId, lang: 'en', statement, kind: 'fact', basis: 'self_report', validFrom: '2026-01-01', validTo: null,
  sourceEventId: 'E1', createdAt: '2026-06-01T12:00:00+08:00', revoked: false, ...patch });
const query = (queryId: string, text: string, patch: Partial<PublicQuery> = {}): PublicQuery => ({
  queryId, lang: 'en', text, asOf: '2026-01-01', ...patch });
const options = { epochs: 30, learningRate: 0.1, l2: 0.01, maxNegativesPerQuery: 4,
  minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 };
const memories = [memory('a', 'crimson lantern'), memory('b', 'silver bell'), memory('r', 'crimson lantern revoked', { revoked: true })];
const queries = [query('q1', 'crimson lantern'), query('q2', 'unknown pear'), query('q3', 'crimson lantern'), query('q4', 'unknown pear')];
function prepared(kind: 'full' | 'native4' = 'full'): PreparedRetrieval {
  return prepareRetrieval(memories, kind === 'full' ? queries : queries.map(row => ({ ...row, grant: ['a', 'b', 'r'] })), kind, snapshot, inputs);
}
function bank(data: PreparedRetrieval): RetrievalVectorBank {
  const vectors = new Map<string, readonly number[]>();
  for (const row of data.memories) vectors.set('m:' + row.memoryId, axis(row.memoryId === 'a' ? 0 : 1));
  for (const row of data.queries) vectors.set('q:' + row.queryId, axis(row.queryId === 'q1' || row.queryId === 'q3' ? 0 : 2));
  return { modelManifestSha256: pin, workerSha256: pin, vectors };
}
function labels(data: PreparedRetrieval): RetrievalLabelProjection {
  return { format: 'memory-retrieval-label-projection-v1', pool: data.pool, queriesSha256: data.inputs.queriesSha256,
    semanticFamilyMapSha256: hash('independently supplied developer numerical partitions'), examples: data.queries.map((row, i) => ({
      queryId: row.queryId, familyId: i < 2 ? 'fit-family' : 'calibration-family', partition: i < 2 ? 'fit' : 'calibration',
      relevantMemoryIds: i % 2 === 0 ? ['a'] : [] })) };
}
function fixtureDirectory(): string {
  const temp = process.env.TMPDIR;
  assert.ok(temp, 'launcher must bind its indexed external TEMP/TMP/TMPDIR');
  return mkdtempSync(join(temp, 'memory-eval-'));
}
const save = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value) + '\n', { flag: 'wx' });
const lines = (path: string, values: readonly unknown[]) => writeFileSync(path, values.map(value => JSON.stringify(value)).join('\n') + '\n', { flag: 'wx' });
const worker = fileURLToPath(new URL('../scripts/memory-embedding-worker.py', import.meta.url));
const cli = fileURLToPath(new URL('../scripts/memory-retrieval-eval.ts', import.meta.url));
function syntheticReceipt(data: PreparedRetrieval, overrides: Readonly<{ changeText?: boolean; reverseOutput?: boolean;
  failedIndex?: boolean; extraQuery?: boolean; wrongNorm?: boolean }> = {}) {
  const directory = fixtureDirectory(), runDirectory = join(directory, 'worker'); mkdirSync(runDirectory);
  const inputRows = retrievalEmbeddingInput(data).map(row => ({ ...row }));
  if (overrides.changeText) inputRows[0]!.text = 'different original text';
  if (overrides.extraQuery) inputRows.push({ id: 'q:extra', text: 'extra safe query', kind: 'query' });
  const inputPath = join(directory, 'input.jsonl'); lines(inputPath, inputRows);
  const inputBytes = readFileSync(inputPath), originalBank = bank(data);
  const outputRows = inputRows.map(row => ({ id: row.id, embedding: originalBank.vectors.get(row.id) ?? axis(3) }));
  if (overrides.reverseOutput) outputRows.reverse();
  if (overrides.wrongNorm) outputRows[0]!.embedding = new Array<number>(384).fill(0);
  const outputPath = join(runDirectory, 'embeddings.jsonl'); lines(outputPath, outputRows);
  const outputBytes = readFileSync(outputPath), workerSha256 = hash(readFileSync(worker));
  const report = { format: 'memory-e5-report-v1', status: 'complete', model: { modelId: 'intfloat/multilingual-e5-small',
    revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: pin,
    revisionBinding: 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES',
    files: ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors']
      .map(path => ({ path, bytes: 1, sha256: pin })) }, workerSha256,
    input: { sha256: hash(inputBytes), bytes: inputBytes.length, rows: inputRows.length,
      queryRows: inputRows.filter(row => row.kind === 'query').length, passageRows: data.memories.length },
    output: { path: 'embeddings.jsonl', bytes: outputBytes.length, sha256: hash(outputBytes), shape: [outputRows.length, 384], dtype: 'float32' },
    policy: { device: 'cpu', batchSize: 1, maxLength: 512, prefix: 'KIND_COLON_SPACE_FOR_ALL_LANGUAGES', pooling: 'ATTENTION_MASK_MEAN',
      normalization: 'L2', attention: 'eager', training: false, network: 'LOCAL_FILES_ONLY_OFFLINE',
      allocatorCapScope: 'PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY' }, actual: { developerPlaceholder: true }, durationSeconds: 0 };
  save(join(runDirectory, 'report.json'), report);
  save(join(runDirectory, 'INDEX.json'), { format: 'memory-e5-run-index-v1', state: overrides.failedIndex ? 'FAILED' : 'COMPLETE',
    code: null, report: 'report.json', embeddings: 'embeddings.jsonl', scope: 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE' });
  const manifestPath = join(directory, 'bank.json');
  save(manifestPath, { format: 'memory-retrieval-e5-bank-v1', inputPath, inputSha256: hash(inputBytes), runDirectory,
    indexSha256: hash(readFileSync(join(runDirectory, 'INDEX.json'))), reportSha256: hash(readFileSync(join(runDirectory, 'report.json'))),
    modelManifestSha256: pin, workerSha256, exitCode: 0 });
  return { manifestPath, sha256: hash(readFileSync(manifestPath)), directory };
}

test('prepare passes only original safe text to E5 and retains historical records while excluding revocation', () => {
  const data = prepared();
  assert.equal(data.sourceMemoryCount, 3); assert.deepEqual(data.revokedIds, ['r']);
  assert.deepEqual(retrievalEmbeddingInput(data).map(row => row.id), ['m:a', 'm:b', 'q:q1', 'q:q2', 'q:q3', 'q:q4']);
  assert.equal(retrievalEmbeddingInput(data)[0]!.text, 'crimson lantern');
  assert.ok(Date.parse(data.memories[0]!.createdAt) > Date.parse(data.queries[0]!.asOf));
  assert.equal(rankRetrieval(data, bank(data), 'dense').results.length, 4);
  const expired = prepareRetrieval([memory('a', 'crimson lantern', { validTo: '2026-01-02' })], [queries[0]!], 'full', snapshot, inputs);
  assert.deepEqual(rankRetrieval(expired, bank(expired), 'dense').results[0]!.ranked, ['a']);
  assert.throws(() => prepareRetrieval([{ ...memories[0], gold: {} }], queries, 'full', snapshot, inputs), /MEMORY_EVAL_FIELDS/u);
  assert.throws(() => prepareRetrieval(memories, [{ ...queries[0], category: 'literal', gold_groups: [['a']] }], 'full', snapshot, inputs), /MEMORY_EVAL_FIELDS/u);
});

test('native4 consumes its own approved candidates, and empty grants preserve an explicit result row', () => {
  const full = prepared(), restricted = prepareRetrieval(memories,
    [query('q1', 'crimson lantern', { grant: ['b', 'r'] }), query('q2', 'unknown pear', { grant: [] })], 'native4', snapshot, inputs);
  assert.equal(rankRetrieval(full, bank(full), 'dense').results[0]!.ranked[0], 'a');
  const result = rankRetrieval(restricted, bank(full), 'dense');
  assert.deepEqual(result.results, [{ queryId: 'q1', ranked: ['b'], abstain: false }, { queryId: 'q2', ranked: [], abstain: true }]);
  assert.deepEqual(result.diagnostics.map(row => row.candidateCount), [1, 0]);
  assert.equal(result.calibration, 'UNCALIBRATED_BASELINE');
});

test('real v1 fit changes coefficients and calibrates all three arms with complete result denominators', () => {
  const data = prepared(), vectors = bank(data), fitted = fitRetrieval(data, vectors, labels(data), options);
  assert.equal(fitted.status, 'QUALIFIED'); assert.ok(fitted.report.coefficientL2Delta > 0);
  assert.ok(fitted.report.finalLoss < fitted.report.initialLoss);
  assert.equal(fitted.report.fitQueries, 2); assert.equal(fitted.report.calibrationQueries, 2);
  for (const mode of ['lexical', 'dense', 'hybrid'] as const) {
    const result = rankRetrieval(data, vectors, mode, fitted.artifact);
    assert.equal(result.calibration, 'QUALIFIED');
    assert.deepEqual(result.results.map(row => row.abstain), [false, true, false, true]);
    assert.deepEqual(result.results.filter(row => !row.abstain).map(row => row.ranked[0]), ['a', 'a']);
  }
  assert.throws(() => rankRetrieval(prepared('native4'), vectors, 'hybrid', fitted.artifact), /POLICY_BINDING/u);
});

test('native fit distinguishes identical queries with different pools instead of reusing full-pool gaps', () => {
  const data = prepareRetrieval(memories, queries.map((row, i) => ({ ...row, text: 'crimson lantern', grant: i % 2 === 0 ? ['a', 'b'] : ['b'] })),
    'native4', snapshot, inputs);
  const baseBank = bank(data), vectors = { ...baseBank, vectors: new Map([...baseBank.vectors,
    ...data.queries.map(row => ['q:' + row.queryId, axis(0)] as const)]) };
  const fitted = fitRetrieval(data, vectors, labels(data), options);
  const result = rankRetrieval(data, vectors, 'dense', fitted.artifact);
  assert.deepEqual(result.results.map(row => row.abstain), [false, true, false, true]);
  assert.deepEqual(result.diagnostics.map(row => row.candidateCount), [2, 1, 2, 1]);
  const badLabels = { ...labels(data), examples: labels(data).examples.map((row, i) => i === 1 ? { ...row, relevantMemoryIds: ['a'] } : row) };
  assert.throws(() => fitRetrieval(data, vectors, badLabels, options), /DEVELOPMENT_REF_OUTSIDE_POOL/u);
});

test('fit refuses missing semantic map, crossed families, missing query labels and revoked positives', () => {
  const data = prepared(), vectors = bank(data), original = labels(data);
  const { semanticFamilyMapSha256: _pin, ...missing } = original;
  assert.throws(() => fitRetrieval(data, vectors, missing, options), /FAMILY_MAP_REQUIRED/u);
  assert.throws(() => fitRetrieval(data, vectors, { ...original, examples: original.examples.map(row => ({ ...row, familyId: 'crossed' })) }, options), /FAMILY_LEAKAGE/u);
  assert.throws(() => fitRetrieval(data, vectors, { ...original, examples: original.examples.slice(1) }, options), /LABEL_COVERAGE/u);
  assert.throws(() => fitRetrieval(data, vectors, { ...original, examples: original.examples.map((row, i) => i === 0 ? { ...row, relevantMemoryIds: ['r'] } : row) }, options), /DEVELOPMENT_REF_OUTSIDE_POOL/u);
});

test('unqualified frozen policy keeps every query as abstention; no diagnostic rank becomes an answer', () => {
  const data = prepared(), vectors = bank(data), fitted = fitRetrieval(data, vectors, labels(data), options);
  const unqualified = { status: 'NO_QUALIFIED_POLICY' as const, minimumTopScore: null, minimumGap: null, counts: null };
  const artifact = { ...fitted.artifact, policy: { ...fitted.artifact.policy, calibration: { lexical: unqualified, dense: unqualified, hybrid: unqualified } } };
  const result = rankRetrieval(data, vectors, 'hybrid', artifact);
  assert.equal(result.results.length, queries.length); assert.ok(result.results.every(row => row.abstain && row.ranked.length === 0));
  assert.ok(result.diagnostics.every(row => row.ranked.length > 0 && row.hits.length === 0));
});

test('vector loader binds exact input text, order, output norm and original complete receipts', () => {
  const data = prepared(), good = syntheticReceipt(data);
  assert.equal(loadRetrievalVectorBank(data, good.manifestPath, good.sha256).vectors.size, 6);
  for (const [override, expected] of [
    [{ changeText: true }, /E5_TEXT_BINDING/u], [{ reverseOutput: true }, /E5_OUTPUT_ORDER/u],
    [{ failedIndex: true }, /WORKER_INDEX/u], [{ wrongNorm: true }, /VECTOR_NORM/u],
  ] as const) {
    const fixture = syntheticReceipt(data, override);
    assert.throws(() => loadRetrievalVectorBank(data, fixture.manifestPath, fixture.sha256), expected);
  }
  assert.throws(() => loadRetrievalVectorBank(data, good.manifestPath, hash('wrong manifest')), /FILE_HASH/u);
});

test('native4 reuses a full E5 query superset without authorizing extra candidates', () => {
  const data = prepared('native4'), fixture = syntheticReceipt(data, { extraQuery: true });
  const vectors = loadRetrievalVectorBank(data, fixture.manifestPath, fixture.sha256);
  assert.equal(vectors.vectors.size, 7); assert.equal(rankRetrieval(data, vectors, 'dense').results.length, 4);
  assert.throws(() => loadRetrievalVectorBank(prepared(), fixture.manifestPath, fixture.sha256), /E5_EXTRA_ROW/u);
});

test('real CLI prepare/fit/rank is composable, writes all rows and refuses output reuse without modifying it', () => {
  const directory = fixtureDirectory(), memoryPath = join(directory, 'memories.jsonl'), queryPath = join(directory, 'queries.jsonl');
  lines(memoryPath, memories); lines(queryPath, queries);
  const run = (args: string[]) => spawnSync(process.execPath, [cli, ...args], { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const preparePath = join(directory, 'prepare');
  const preparation = run(['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'full', '--snapshot-as-of', snapshot, '--output-dir', preparePath]);
  assert.equal(preparation.status, 0, preparation.stderr);
  const data = JSON.parse(readFileSync(join(preparePath, 'prepared.json'), 'utf8')) as PreparedRetrieval;
  const receipt = syntheticReceipt(data), labelPath = join(directory, 'labels.json'), optionPath = join(directory, 'options.json');
  save(labelPath, labels(data)); save(optionPath, options);
  const common = ['--prepared', preparePath, '--vectors-manifest', receipt.manifestPath, '--vectors-manifest-sha256', receipt.sha256];
  const fitPath = join(directory, 'fit');
  const fit = run(['fit', ...common, '--labels', labelPath, '--labels-sha256', hash(readFileSync(labelPath)), '--fit-options', optionPath,
    '--fit-options-sha256', hash(readFileSync(optionPath)), '--output-dir', fitPath]);
  assert.equal(fit.status, 0, fit.stderr);
  const rankPath = join(directory, 'rank'), policyPath = join(fitPath, 'policy.json');
  const args = ['rank', ...common, '--mode', 'hybrid', '--policy', policyPath, '--policy-sha256', hash(readFileSync(policyPath)), '--output-dir', rankPath];
  const ranked = run(args); assert.equal(ranked.status, 0, ranked.stderr);
  const before = readFileSync(join(rankPath, 'results.jsonl'));
  const resultRows = before.toString('utf8').trim().split('\n').map(value => JSON.parse(value) as Record<string, unknown>);
  assert.equal(resultRows.length, queries.length); assert.ok(resultRows.every(row => Object.keys(row).sort().join(',') === 'abstain,queryId,ranked'));
  assert.equal(run(args).status, 1); assert.deepEqual(readFileSync(join(rankPath, 'results.jsonl')), before);
  const failPath = join(directory, 'failed'), bad = run(['rank', ...common, '--mode', 'hybrid', '--output-dir', failPath]);
  assert.equal(bad.status, 1); assert.match(bad.stderr, /MEMORY_EVAL_POLICY_REQUIRED/u);
  assert.doesNotMatch(bad.stderr, /crimson|unknown pear/u);
  assert.equal((JSON.parse(readFileSync(join(failPath, 'result.json'), 'utf8')) as { status: string }).status, 'failed');
});
