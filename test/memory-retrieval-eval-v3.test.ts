import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { prepareRetrieval, retrievalEmbeddingInput } from '../scripts/memory-retrieval-eval.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery } from '../scripts/memory-retrieval-eval.ts';
import { fitMemoryRetrievalV3, rankMemoryRetrievalV3, loadMemoryRetrievalV3Prepared, loadMemoryRetrievalV3Bank,
  prepareMemoryRerank, calibrateMemoryRerank, rankMemoryRerank, loadMemoryRerankScores,
  MEMORY_RERANK_MODEL, MEMORY_RERANK_TEMPLATE, MEMORY_RERANK_RECIPE } from '../scripts/memory-retrieval-eval-v3.ts';
import type { RetrievalV3Bank, RetrievalV3Policy, MemoryRerankPreparation, MemoryRerankScores } from '../scripts/memory-retrieval-eval-v3.ts';
import { calibrateMemoryRankObservations } from '../src/memory-hybrid-retrieval.ts';

// Developer arithmetic fixtures and placeholder receipts; no formal families, model weights or sealed input.
const sha = (value: string | Buffer) => createHash('sha256').update(value).digest('hex');
const pin = sha('developer placeholder'), snapshot = '2026-12-29T00:00:00.000Z';
const unit = () => [1, ...new Array<number>(383).fill(0)];
const memory = (memoryId: string, from: string | null, to: string | null, revoked = false): PublicMemory => ({
  memoryId, lang: 'en', statement: 'shared retained fact', kind: 'fact', basis: 'self_report', validFrom: from, validTo: to,
  sourceEventId: 'E1', createdAt: '2026-06-01T00:00:00Z', revoked });
const memories = [memory('old', '2026-01-10', '2026-01-19'), memory('new', '2026-01-20', null), memory('revoked', null, null, true)];
const queries: PublicQuery[] = (['fit', 'calibration'] as const).flatMap(partition => ['old', 'new', 'none'].map(target => ({
  queryId: partition + '-' + target, lang: 'en' as const, text: 'shared retained fact',
  asOf: target === 'old' ? '2026-01-12' : target === 'new' ? '2026-01-23' : '2026-01-05' })));
const options = { epochs: 200, learningRate: 0.05, l2: 0.001, maxNegativesPerQuery: 32,
  minimumAnswerableCoverage: 0.85, minimumNoAnswerRejection: 0.9, maximumWrongTopRate: 0.1 };
function prepared(pool: 'full' | 'native4' = 'full') {
  return prepareRetrieval(memories, pool === 'full' ? queries : queries.map(row => ({ ...row, grant: ['old', 'new', 'revoked'] })),
    pool, snapshot, { memoriesSha256: pin, queriesSha256: pin });
}
function bank(data: PreparedRetrieval): RetrievalV3Bank {
  return { binding: { encoder: 'e5', modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
    representation: 'E5_PREFIX_MASKED_MEAN_L2_512_FP32_384', modelManifestSha256: pin, workerSha256: pin,
    consumerSha256: pin, rankerSha256: pin, legacyConsumerSha256: pin },
    receipt: { manifestSha256: pin, inputSha256: pin, outputSha256: pin, indexSha256: pin, reportSha256: pin },
    vectors: new Map(retrievalEmbeddingInput(data).map(row => [row.id, unit()])) };
}
function numericalFamily(partition: string, target: string): string {
  // Only exercise the fixed hash splitter. These are not independent semantic quality families.
  for (let i = 0; i < 100; i++) {
    const value = 'developer-' + target + '-' + i;
    const assigned = createHash('sha256').update('MEM-RET-v1:20261105:' + value).digest().readUInt32BE(0) % 10 < 7 ? 'fit' : 'calibration';
    if (assigned === partition) return value;
  }
  throw new Error('fixture family unavailable');
}
function labels(data: PreparedRetrieval) {
  return { format: 'memory-retrieval-label-projection-v1', pool: data.pool, queriesSha256: data.inputs.queriesSha256,
    semanticFamilyMapSha256: pin, examples: data.queries.map(row => {
      const [partition, target] = row.queryId.split('-');
      return { queryId: row.queryId, familyId: numericalFamily(partition!, target!), partition,
        relevantMemoryIds: target === 'none' ? [] : [target!] };
    }) };
}
function directory(): string {
  assert.ok(process.env.TMPDIR, 'launcher must bind indexed external TEMP/TMP/TMPDIR');
  return mkdtempSync(join(process.env.TMPDIR, 'memory-v3-'));
}
const save = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value) + '\n', { flag: 'wx' });
const lines = (path: string, values: readonly unknown[]) => writeFileSync(path, values.map(value => JSON.stringify(value)).join('\n') + '\n', { flag: 'wx' });
const script = fileURLToPath(new URL('../scripts/memory-retrieval-eval-v3.ts', import.meta.url));
const originalScript = fileURLToPath(new URL('../scripts/memory-retrieval-eval.ts', import.meta.url));
function receipt(data: PreparedRetrieval) {
  const root = directory(), runDirectory = join(root, 'worker'); mkdirSync(runDirectory);
  const inputRows = retrievalEmbeddingInput(data), inputPath = join(root, 'input.jsonl'); lines(inputPath, inputRows);
  const outputPath = join(runDirectory, 'embeddings.jsonl'); lines(outputPath, inputRows.map(row => ({ id: row.id, embedding: unit() })));
  const input = readFileSync(inputPath), output = readFileSync(outputPath);
  const workerSha256 = sha(readFileSync(fileURLToPath(new URL('../scripts/memory-embedding-worker.py', import.meta.url))));
  const report = { format: 'memory-e5-report-v1', status: 'complete', model: { modelId: 'intfloat/multilingual-e5-small',
    revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: pin, revisionBinding: 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES',
    files: ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors'].map(path => ({ path, bytes: 1, sha256: pin })) },
    workerSha256, input: { sha256: sha(input), bytes: input.length, rows: inputRows.length, queryRows: data.queries.length, passageRows: data.memories.length },
    output: { path: 'embeddings.jsonl', bytes: output.length, sha256: sha(output), shape: [inputRows.length, 384], dtype: 'float32' },
    policy: { device: 'cpu', batchSize: 1, maxLength: 512, prefix: 'KIND_COLON_SPACE_FOR_ALL_LANGUAGES', pooling: 'ATTENTION_MASK_MEAN',
      normalization: 'L2', attention: 'eager', training: false, network: 'LOCAL_FILES_ONLY_OFFLINE', allocatorCapScope: 'PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY' },
    actual: { developerPlaceholder: true }, durationSeconds: 0 };
  save(join(runDirectory, 'report.json'), report);
  save(join(runDirectory, 'INDEX.json'), { format: 'memory-e5-run-index-v1', state: 'COMPLETE', code: null, report: 'report.json',
    embeddings: 'embeddings.jsonl', scope: 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE' });
  const manifest = join(root, 'bank.json'); save(manifest, { format: 'memory-retrieval-e5-bank-v1', inputPath, inputSha256: sha(input), runDirectory,
    indexSha256: sha(readFileSync(join(runDirectory, 'INDEX.json'))), reportSha256: sha(readFileSync(join(runDirectory, 'report.json'))),
    modelManifestSha256: pin, workerSha256, exitCode: 0 });
  return { manifest, manifestSha256: sha(readFileSync(manifest)), outputPath, root };
}

function qwenReceipt() {
  // Exact fixed bank shape, but synthetic text, axis vectors and CPU receipts; no worker/model is executed.
  const sourceMemories: PublicMemory[] = [...memories, ...Array.from({ length: 2031 }, (_, i) =>
    ({ ...memory('background-' + i, null, null), statement: 'developer background ' + i }))];
  const allQueries: PublicQuery[] = [...queries, ...Array.from({ length: 294 }, (_, i): PublicQuery =>
    ({ queryId: 'extra-' + i, lang: 'ja', text: '開発用の質問 ' + i, asOf: '2026-01-23' }))];
  const full = prepareRetrieval(sourceMemories, allQueries, 'full', snapshot, { memoriesSha256: pin, queriesSha256: pin });
  const native: PreparedRetrieval = { ...full, pool: 'native4', queries: full.queries.slice(0, 298).map((row, i) =>
    ({ ...row, grant: i < queries.length ? ['old', 'new', 'revoked'] : [] })) };
  const root = directory(), runDirectory = join(root, 'worker'); mkdirSync(runDirectory);
  save(join(root, 'fixture-INDEX.json'), { scope: 'DEVELOPER_SYNTHETIC_QWEN_RECEIPTS_NO_MODEL_EXECUTION' });
  const originalRows = retrievalEmbeddingInput(full), inputRows = originalRows.map(row => ({ rowid: row.id, text: row.text, kind: row.kind }));
  const inputPath = join(root, 'input.jsonl'), outputPath = join(runDirectory, 'embeddings.jsonl');
  lines(inputPath, inputRows); lines(outputPath, inputRows.map(row => ({ rowid: row.rowid, embedding: unit() })));
  const input = readFileSync(inputPath), output = readFileSync(outputPath);
  const worker = fileURLToPath(new URL('../scripts/memory-qwen-embedding-worker.py', import.meta.url)), workerSha256 = sha(readFileSync(worker));
  const assets = [
    { path: 'config.json', bytes: 727, sha256: 'b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9' },
    { path: 'config_sentence_transformers.json', bytes: 215, sha256: '10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961' },
    { path: 'model.safetensors', bytes: 1191586416, sha256: '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd' },
    { path: 'tokenizer.json', bytes: 11423705, sha256: 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a' },
    { path: 'tokenizer_config.json', bytes: 9706, sha256: '253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0' },
  ];
  const report = { format: 'memory-qwen-report-v1', status: 'complete', model: { modelId: 'Qwen/Qwen3-Embedding-0.6B',
    revision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', manifestSha256: pin,
    revisionBinding: 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES', files: assets },
    assetObservation: { expectedModelId: 'Qwen/Qwen3-Embedding-0.6B', expectedRevision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
      files: assets.map(row => ({ ...row, status: 'OBSERVED' })), manifestHashMatches: true, manifestSha256Expected: pin,
      manifestSha256Observed: pin, status: 'VERIFIED' }, workerSha256,
    input: { sha256: sha(input), bytes: input.length, rows: 2333, passageRows: 2033, queryRows: 300,
      rowOrderSha256: sha(JSON.stringify(inputRows.map(row => row.rowid))) },
    output: { path: 'embeddings.jsonl', bytes: output.length, sha256: sha(output), shape: [2333, 384], dtype: 'float32' },
    policy: { allocatorCapScope: 'PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY', allocatorLimitBytes: 3221225472,
      attention: 'eager', automaticRetry: false, batchSize: 8, deadlineScope: 'COOPERATIVE_ROOT_ENFORCES_WALL_TIMEOUT',
      deadlineSeconds: 600, device: 'cpu', expectedPassageRows: 2033, expectedQueryRows: 300, inferenceDtype: 'float16',
      maxForwardBatches: 292, maxInputRows: 2333, maxLength: 512, network: 'LOCAL_FILES_ONLY_OFFLINE',
      normalization: 'FLOAT32_L2_AFTER_PROJECTION', paddingSide: 'left', passagePrefix: 'NONE', pooling: 'LAST_ATTENTION_MASK_ONE',
      probeForward: false, projection: 'FIRST_384_OF_1024', queryPromptSha256: '9fab7feb99edb69f560d85cf1bb849dd556c37f383d0336574f78f1303e90740',
      specialTokens: 'PINNED_FAST_TOKENIZER_ADD_SPECIAL_TOKENS_TRUE', training: false, truncationSide: 'right', useCache: false },
    actual: { batchShapes: Array.from({ length: 292 }, (_, i) => { const n = Math.min(8, 2333 - i * 8);
      return { input: [n, 3], hidden: [n, 3, 1024], output: [n, 384] }; }),
      cpuPeakAllocation: 'NOT_MEASURED', cudaAllocatorLimitBytes: null, cudaPeakAllocatedBytes: null, cudaPeakReservedBytes: null,
      environment: { python: 'synthetic', system: 'synthetic', torch: 'synthetic', transformers: 'synthetic', tokenizers: 'synthetic',
        safetensors: 'synthetic', torchCuda: null, torchThreads: 1, torchInteropThreads: 1 },
      forwardBatchesAttempted: 292, forwardBatchesCompleted: 292, inferenceSeconds: 0.1, loadSeconds: 0.1,
      removedTokens: 0, rowsWritten: 2333, tokenizedRows: 2333, truncatedRows: 0, unwrittenRows: 0,
      tokenization: inputRows.map(row => ({ rowid: row.rowid, kind: row.kind, originalTokens: 3, inputTokens: 3, removedTokens: 0, truncated: false })) },
    durationSeconds: 1 };
  const reportPath = join(runDirectory, 'report.json'), indexPath = join(runDirectory, 'INDEX.json');
  save(reportPath, report); save(indexPath, { format: 'memory-qwen-run-index-v1', state: 'COMPLETE', code: null,
    report: 'report.json', embeddings: 'embeddings.jsonl', scope: 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE' });
  const launcherIndexPath = join(root, 'INDEX.json'), launcherResultPath = join(root, 'RESULT.json');
  save(launcherIndexPath, { scope: 'ONE_FROZEN_QWEN384_DEV_BANK', sourceCommit: 'e'.repeat(40), rootHead: 'a'.repeat(40),
    hashes: { source: workerSha256, input: sha(input), oldInput: sha(originalRows.map(row => JSON.stringify(row)).join('\n') + '\n'), manifest: pin },
    rows: 2333, passages: 2033, queries: 300, conversion: 'id renamed rowid only; original order,text,kind unchanged',
    command: [process.execPath, '-I', '-B', worker, '--model-dir', join(root, 'unused-model'), '--manifest', join(root, 'unused-model-manifest.json'),
      '--manifest-sha256', pin, '--input', inputPath, '--output-dir', runDirectory, '--device', 'cpu', '--batch-size', '8'],
    hardTimeoutSeconds: 600, allocatorCapBytes: 3221225472, automaticReplay: false, formalSealed: 'NOT_RUN', createdAt: snapshot });
  save(launcherResultPath, { exit: 0, timedOut: false, seconds: 2, workerUnchanged: true, inputUnchanged: true, manifestUnchanged: true,
    stdoutSha256: pin, stderrSha256: pin, automaticReplay: false, workerReportSha256: sha(readFileSync(reportPath)) });
  const manifest = join(root, 'bank.json'); save(manifest, { format: 'memory-retrieval-qwen-bank-v1', inputPath, inputSha256: sha(input), runDirectory,
    indexSha256: sha(readFileSync(indexPath)), reportSha256: sha(readFileSync(reportPath)), modelManifestSha256: pin, workerSha256, exitCode: 0,
    launcherIndexPath, launcherIndexSha256: sha(readFileSync(launcherIndexPath)), launcherResultPath, launcherResultSha256: sha(readFileSync(launcherResultPath)) });
  return { root, full, native, sourceMemories, manifest, manifestSha256: sha(readFileSync(manifest)), outputPath, launcherIndexPath, launcherResultPath };
}

test('v3 consumer learns dates from the original public fields and keeps unknown concept/mm unavailable', () => {
  const data = prepared(), vectors = bank(data), fitted = fitMemoryRetrievalV3(data, vectors, labels(data), options);
  assert.equal(fitted.status, 'QUALIFIED'); assert.deepEqual(fitted.report.options, { ...options, version: 3, pool: { kind: 'full', expectedSize: 2 } });
  for (const name of ['conceptAssociation', 'conflictSupport', 'multimodalScore', 'coverage', 'disagreement']) {
    assert.equal(fitted.artifact.policy.centers[fitted.report.features.indexOf(name + 'Known')], 0);
    assert.equal(fitted.artifact.policy.coefficients[fitted.report.features.indexOf(name) + 1], 0);
  }
  const result = rankMemoryRetrievalV3(data, vectors, 'hybrid', fitted.artifact);
  assert.deepEqual(result.results.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  assert.equal(result.results.length, data.queries.length);
  assert.ok(result.diagnostics.every(row => row.ranked.length === 2 && row.candidateCount === 2));
  assert.equal(data.snapshotAsOfMs, Date.parse(snapshot));
  assert.ok(Date.parse(data.memories[0]!.createdAt) > Date.parse(data.queries[0]!.asOf));
});

test('v3 refuses changed family assignment, incomplete labels, revoked refs and leaked raw annotations', () => {
  const data = prepared(), vectors = bank(data), original = labels(data);
  assert.throws(() => fitMemoryRetrievalV3(data, vectors, { ...original,
    examples: original.examples.map((row, i) => i === 0 ? { ...row, partition: 'calibration' } : row) }, options), /FROZEN_FAMILY_SPLIT/);
  assert.throws(() => fitMemoryRetrievalV3(data, vectors, { ...original, examples: original.examples.slice(1) }, options), /LABEL_COVERAGE/);
  assert.throws(() => fitMemoryRetrievalV3(data, vectors, { ...original,
    examples: original.examples.map((row, i) => i === 0 ? { ...row, relevantMemoryIds: ['revoked'] } : row) }, options), /DEVELOPMENT_REF_OUTSIDE_POOL/);
  assert.throws(() => rankMemoryRetrievalV3({ ...data, queries: data.queries.map(row => ({ ...row, gold_groups: [['old']] })) }, vectors, 'dense'), /FIELDS/);
});

test('v3 keeps full/native policies separate, preserves empty native result rows and binds source/model identities', () => {
  const full = prepared(), native = prepared('native4'), vectors = bank(full);
  const fitted = fitMemoryRetrievalV3(full, vectors, labels(full), options);
  assert.throws(() => rankMemoryRetrievalV3(native, vectors, 'hybrid', fitted.artifact), /POLICY/);
  const nativePolicy = fitMemoryRetrievalV3(native, vectors, labels(native), options).artifact;
  assert.equal(rankMemoryRetrievalV3(native, vectors, 'hybrid', nativePolicy).results.length, 6);
  const emptyGrant = { ...native, queries: native.queries.map(row => ({ ...row, grant: [] })) };
  assert.ok(rankMemoryRetrievalV3(emptyGrant, vectors, 'dense').results.every(row => row.abstain && row.ranked.length === 0));
  assert.throws(() => rankMemoryRetrievalV3(full, { ...vectors, binding: { ...vectors.binding, modelManifestSha256: sha('different assets') } }, 'hybrid', fitted.artifact), /POLICY_BINDING/);
  assert.throws(() => rankMemoryRetrievalV3(full, { ...vectors, binding: { ...vectors.binding, consumerSha256: sha('different feature adapter') } }, 'hybrid', fitted.artifact), /POLICY_BINDING/);
  const nextBank = { ...vectors, receipt: { ...vectors.receipt, inputSha256: sha('new corpus input'), outputSha256: sha('new corpus output') } };
  assert.equal(rankMemoryRetrievalV3({ ...full, inputs: { memoriesSha256: sha('new memories'), queriesSha256: sha('new queries') } }, nextBank, 'hybrid', fitted.artifact).results.length, 6);
});

test('v3 preserves E5 output verification and refuses to relabel its receipt as Qwen', () => {
  const data = prepared(), fixture = receipt(data);
  assert.throws(() => loadMemoryRetrievalV3Bank(data, 'qwen', fixture.manifest, fixture.manifestSha256), /MEMORY_QWEN_BANK_FIELDS/);
  const loaded = loadMemoryRetrievalV3Bank(data, 'e5', fixture.manifest, fixture.manifestSha256);
  assert.equal(loaded.binding.encoder, 'e5'); assert.equal(loaded.receipt.outputSha256, sha(readFileSync(fixture.outputPath)));
  assert.equal(loaded.binding.consumerSha256, sha(readFileSync(script)));
  assert.equal(loaded.binding.legacyConsumerSha256, sha(readFileSync(originalScript)));
  writeFileSync(fixture.outputPath, '\n', { flag: 'a' });
  assert.throws(() => loadMemoryRetrievalV3Bank(data, 'e5', fixture.manifest, fixture.manifestSha256), /FILE_HASH/);
});

test('original prepare output feeds the real v3 fit/rank CLI without re-embedding or rewriting old artifacts', () => {
  const root = directory(), memoryPath = join(root, 'memories.jsonl'), queryPath = join(root, 'queries.jsonl');
  lines(memoryPath, memories); lines(queryPath, queries);
  const run = (entry: string, args: readonly string[]) => spawnSync(process.execPath, [entry, ...args], { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const original = join(root, 'original-prepare');
  const preparation = run(originalScript, ['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'full', '--snapshot-as-of', snapshot, '--output-dir', original]);
  assert.equal(preparation.status, 0, preparation.stderr);
  const originalBytes = readFileSync(join(original, 'prepared.json')), preparedSha256 = sha(originalBytes);
  const data = loadMemoryRetrievalV3Prepared(original, preparedSha256); assert.deepEqual(data.queries, queries);
  assert.throws(() => loadMemoryRetrievalV3Prepared(original, sha('wrong prepared pin')), /FILE_HASH/);
  const fixture = receipt(data), labelPath = join(root, 'labels.json'), optionPath = join(root, 'options.json');
  save(labelPath, labels(data)); save(optionPath, options);
  const common = ['--encoder', 'e5', '--prepared', original, '--prepared-sha256', preparedSha256,
    '--vectors-manifest', fixture.manifest, '--vectors-manifest-sha256', fixture.manifestSha256];
  const fitDir = join(root, 'fit');
  const fit = run(script, ['fit', ...common, '--labels', labelPath, '--labels-sha256', sha(readFileSync(labelPath)),
    '--fit-options', optionPath, '--fit-options-sha256', sha(readFileSync(optionPath)), '--output-dir', fitDir]);
  assert.equal(fit.status, 0, fit.stderr);
  const policy = join(fitDir, 'policy.json'), rankDir = join(root, 'rank');
  const args = ['rank', ...common, '--mode', 'hybrid', '--policy', policy, '--policy-sha256', sha(readFileSync(policy)), '--output-dir', rankDir];
  const result = run(script, args); assert.equal(result.status, 0, result.stderr);
  const output = readFileSync(join(rankDir, 'results.jsonl'));
  const resultRows = output.toString('utf8').trim().split('\n').map(row => JSON.parse(row) as Record<string, unknown>);
  assert.equal(resultRows.length, 6); assert.ok(resultRows.every(row => Object.keys(row).sort().join(',') === 'abstain,queryId,ranked'));
  assert.equal(run(script, args).status, 1); assert.deepEqual(readFileSync(join(rankDir, 'results.jsonl')), output);
  assert.deepEqual(readFileSync(join(original, 'prepared.json')), originalBytes);
  const qwenDir = join(root, 'qwen-refused');
  const qwen = run(script, ['rank', ...common.map(value => value === 'e5' ? 'qwen' : value), '--mode', 'dense', '--output-dir', qwenDir]);
  assert.equal(qwen.status, 1); assert.match(qwen.stderr, /MEMORY_QWEN_BANK_FIELDS/);
  assert.equal((JSON.parse(readFileSync(join(qwenDir, 'result.json'), 'utf8')) as { status: string }).status, 'failed');
});

test('all-revoked native4 prepared keeps every empty-index CLI result and still refuses fitting', () => {
  const root = directory(), memoryPath = join(root, 'revoked.jsonl'), queryPath = join(root, 'native-queries.jsonl');
  lines(memoryPath, [memory('revoked', null, null, true)]);
  const nativeQueries = queries.map((row, i) => ({ ...row, grant: i % 2 === 0 ? [] : ['revoked'] }));
  lines(queryPath, nativeQueries);
  const run = (entry: string, args: readonly string[]) => spawnSync(process.execPath, [entry, ...args], { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const original = join(root, 'original-prepare');
  const preparation = run(originalScript, ['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'native4',
    '--snapshot-as-of', snapshot, '--output-dir', original]);
  assert.equal(preparation.status, 0, preparation.stderr);
  const originalBytes = readFileSync(join(original, 'prepared.json')), data = JSON.parse(originalBytes.toString('utf8')) as PreparedRetrieval;
  assert.deepEqual(data.memories, []); assert.deepEqual(data.revokedIds, ['revoked']); assert.equal(data.sourceMemoryCount, 1);
  const fixture = receipt(data), bankArgs = ['--prepared', original, '--vectors-manifest', fixture.manifest, '--vectors-manifest-sha256', fixture.manifestSha256];
  // The existing consumer proves this query-only bank and prepared artifact are valid.
  const baseline = run(originalScript, ['rank', ...bankArgs, '--mode', 'dense', '--output-dir', join(root, 'original-rank')]);
  assert.equal(baseline.status, 0, baseline.stderr);
  const common = ['--encoder', 'e5', ...bankArgs, '--prepared-sha256', sha(originalBytes)], rankDir = join(root, 'v3-rank');
  const ranked = run(script, ['rank', ...common, '--mode', 'dense', '--output-dir', rankDir]);
  assert.equal(ranked.status, 0, ranked.stderr);
  const output = readFileSync(join(rankDir, 'results.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row));
  assert.deepEqual(output, nativeQueries.map(row => ({ queryId: row.queryId, ranked: [], abstain: true })));
  const diagnostics = readFileSync(join(rankDir, 'diagnostics.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as Record<string, unknown>);
  assert.ok(diagnostics.every(row => row.reason === 'empty-index' && row.candidateCount === 0 && row.topScore === null));
  assert.deepEqual(loadMemoryRetrievalV3Prepared(original, sha(originalBytes)).queries, nativeQueries);
  assert.deepEqual(readFileSync(join(original, 'prepared.json')), originalBytes);
  const projected = labels(data), labelPath = join(root, 'labels.json'), optionPath = join(root, 'options.json');
  save(labelPath, { ...projected, examples: projected.examples.map(row => ({ ...row, relevantMemoryIds: [] })) }); save(optionPath, options);
  const fitting = run(script, ['fit', ...common, '--labels', labelPath, '--labels-sha256', sha(readFileSync(labelPath)),
    '--fit-options', optionPath, '--fit-options-sha256', sha(readFileSync(optionPath)), '--output-dir', join(root, 'refused-fit')]);
  assert.equal(fitting.status, 1); assert.match(fitting.stderr, /MEMORY_HYBRID_EMPTY_FIT_INDEX/);
  const vectors = bank(data);
  const invalidQueries = [
    { ...nativeQueries[0]!, lang: 'unknown' }, { ...nativeQueries[0]!, text: ' ' }, { ...nativeQueries[0]!, text: 'x'.repeat(257) },
    { ...nativeQueries[0]!, text: '\0' }, { ...nativeQueries[0]!, text: '\ud800' }, { ...nativeQueries[0]!, asOf: '2026-02-30' },
    { ...nativeQueries[0]!, queryId: 'bad id' }, { ...nativeQueries[0]!, gold_groups: [] },
    { ...nativeQueries[0]!, grant: ['foreign'] }, { ...nativeQueries[0]!, grant: ['revoked', 'revoked'] },
  ];
  for (const invalid of invalidQueries) assert.throws(() => rankMemoryRetrievalV3(
    { ...data, queries: [invalid as PublicQuery] }, vectors, 'dense'), /MEMORY_(?:V3|EVAL)_/);
  assert.throws(() => rankMemoryRetrievalV3({ ...data, queries: [] }, vectors, 'dense'), /MEMORY_(?:V3|EVAL)_/);
  assert.throws(() => rankMemoryRetrievalV3({ ...data, queries: [nativeQueries[0]!, nativeQueries[0]!] }, vectors, 'dense'), /MEMORY_(?:V3|EVAL)_/);
});

test('Qwen fixed full bank feeds native298 without widening grants and binds loader plus launcher provenance', () => {
  const fixture = qwenReceipt(), loaded = loadMemoryRetrievalV3Bank(fixture.full, 'qwen', fixture.manifest, fixture.manifestSha256);
  assert.equal(loaded.vectors.size, 2333);
  if (loaded.binding.encoder !== 'qwen') assert.fail('Qwen loader must select its own binding');
  assert.equal(loaded.binding.modelId, 'Qwen/Qwen3-Embedding-0.6B');
  assert.equal(loaded.binding.revision, '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3');
  assert.equal(loaded.binding.representation, 'QWEN3_INSTRUCT_LAST_NONPAD_FIRST384_FP16_F32L2_512');
  assert.equal(loaded.binding.qwenVectorBankLoaderSha256,
    sha(readFileSync(fileURLToPath(new URL('../scripts/memory-qwen-vector-bank.ts', import.meta.url)))));
  assert.equal(loaded.binding.consumerSha256, sha(readFileSync(script)));
  assert.deepEqual(loaded.receipt, {
    manifestSha256: fixture.manifestSha256,
    inputSha256: sha(readFileSync(join(fixture.root, 'input.jsonl'))), outputSha256: sha(readFileSync(fixture.outputPath)),
    indexSha256: sha(readFileSync(join(fixture.root, 'worker/INDEX.json'))), reportSha256: sha(readFileSync(join(fixture.root, 'worker/report.json'))),
    launcherIndexSha256: sha(readFileSync(fixture.launcherIndexPath)), launcherResultSha256: sha(readFileSync(fixture.launcherResultPath)),
  });
  assert.throws(() => loadMemoryRetrievalV3Bank(fixture.full, 'e5', fixture.manifest, fixture.manifestSha256), /MEMORY_EVAL_FIELDS/);
  const before = JSON.stringify(fixture.native), nativeBank = loadMemoryRetrievalV3Bank(fixture.native, 'qwen', fixture.manifest, fixture.manifestSha256);
  const ranked = rankMemoryRetrievalV3(fixture.native, nativeBank, 'dense');
  assert.equal(ranked.results.length, 298); assert.equal(ranked.calibration, 'UNCALIBRATED_BASELINE');
  ranked.results.forEach((row, i) => {
    assert.equal(row.queryId, fixture.native.queries[i]!.queryId);
    assert.equal(ranked.diagnostics[i]!.candidateCount, i < 6 ? 2 : 0);
    if (i < 6) { assert.deepEqual(new Set(row.ranked), new Set(['old', 'new'])); assert.equal(row.abstain, false); }
    else { assert.deepEqual(row.ranked, []); assert.equal(row.abstain, true); assert.equal(ranked.diagnostics[i]!.reason, 'empty-index'); }
  });
  assert.equal(JSON.stringify(fixture.native), before);
  const zeroLive: PreparedRetrieval = { ...fixture.native, memories: [],
    revokedIds: [...fixture.native.revokedIds, ...fixture.native.memories.map(row => row.memoryId)],
    queries: fixture.native.queries.map(row => ({ ...row, grant: [] })) };
  assert.throws(() => loadMemoryRetrievalV3Bank(zeroLive, 'qwen', fixture.manifest, fixture.manifestSha256), /MEMORY_QWEN_BANK_EXTRA_ROW/);
});

test('Qwen real synthetic CLI uses shared fitting mathematics and rejects cross-encoder or changed source policies', () => {
  const fixture = qwenReceipt(), root = fixture.root, memoryPath = join(root, 'memories.jsonl'), queryPath = join(root, 'queries.jsonl');
  lines(memoryPath, fixture.sourceMemories); lines(queryPath, fixture.native.queries.slice(0, 6));
  const run = (entry: string, args: readonly string[]) => spawnSync(process.execPath, [entry, ...args], { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const original = join(root, 'original-prepare');
  const preparation = run(originalScript, ['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'native4',
    '--snapshot-as-of', snapshot, '--output-dir', original]);
  assert.equal(preparation.status, 0, preparation.stderr);
  const preparedBytes = readFileSync(join(original, 'prepared.json')), data = loadMemoryRetrievalV3Prepared(original, sha(preparedBytes));
  const loaded = loadMemoryRetrievalV3Bank(data, 'qwen', fixture.manifest, fixture.manifestSha256);
  const labelPath = join(root, 'labels.json'), optionPath = join(root, 'options.json'); save(labelPath, labels(data)); save(optionPath, options);
  const common = ['--encoder', 'qwen', '--prepared', original, '--prepared-sha256', sha(preparedBytes),
    '--vectors-manifest', fixture.manifest, '--vectors-manifest-sha256', fixture.manifestSha256];
  const fitDir = join(root, 'fit'), rankDir = join(root, 'rank');
  const fitted = run(script, ['fit', ...common, '--labels', labelPath, '--labels-sha256', sha(readFileSync(labelPath)),
    '--fit-options', optionPath, '--fit-options-sha256', sha(readFileSync(optionPath)), '--output-dir', fitDir]);
  assert.equal(fitted.status, 0, fitted.stderr);
  const policyPath = join(fitDir, 'policy.json'), artifact = JSON.parse(readFileSync(policyPath, 'utf8')) as RetrievalV3Policy;
  assert.deepEqual(artifact.binding, loaded.binding); assert.deepEqual(artifact.fitBank, loaded.receipt);
  const numericalE5 = bank(data), sameNumbers = fitMemoryRetrievalV3(data, numericalE5, labels(data), options);
  assert.deepEqual(artifact.policy, sameNumbers.artifact.policy, 'encoder dispatch must not change fitting or calibration mathematics');
  assert.equal(Object.hasOwn(sameNumbers.artifact.binding, 'qwenVectorBankLoaderSha256'), false);
  const args = ['rank', ...common, '--mode', 'hybrid', '--policy', policyPath, '--policy-sha256', sha(readFileSync(policyPath)), '--output-dir', rankDir];
  const ranked = run(script, args); assert.equal(ranked.status, 0, ranked.stderr);
  const resultRows = readFileSync(join(rankDir, 'results.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { ranked: string[]; abstain: boolean });
  assert.deepEqual(resultRows.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  assert.deepEqual(resultRows.map(row => row.abstain), [false, false, true, false, false, true]);
  assert.throws(() => rankMemoryRetrievalV3(data, loaded, 'hybrid', sameNumbers.artifact), /FIELDS|ENCODER_BINDING|POLICY_BINDING/);
  assert.throws(() => rankMemoryRetrievalV3(data, numericalE5, 'hybrid', artifact), /FIELDS|ENCODER_BINDING|POLICY_BINDING/);
  for (const key of ['workerSha256', 'consumerSha256', 'qwenVectorBankLoaderSha256'])
    assert.throws(() => rankMemoryRetrievalV3(data, loaded, 'hybrid', { ...artifact, binding: { ...artifact.binding, [key]: sha('changed source') } }), /POLICY_BINDING/);
  const missingLoader: Record<string, unknown> = { ...artifact.binding }; delete missingLoader.qwenVectorBankLoaderSha256;
  assert.throws(() => rankMemoryRetrievalV3(data, loaded, 'hybrid', { ...artifact, binding: missingLoader }), /FIELDS/);
  const missingLauncher: Record<string, unknown> = { ...artifact.fitBank }; delete missingLauncher.launcherResultSha256;
  assert.throws(() => rankMemoryRetrievalV3(data, loaded, 'hybrid', { ...artifact, fitBank: missingLauncher }), /FIELDS/);
  const alteredPolicy = join(root, 'changed-loader-policy.json');
  save(alteredPolicy, { ...artifact, binding: { ...artifact.binding, qwenVectorBankLoaderSha256: sha('different loader') } });
  const refused = run(script, ['rank', ...common, '--mode', 'hybrid', '--policy', alteredPolicy,
    '--policy-sha256', sha(readFileSync(alteredPolicy)), '--output-dir', join(root, 'refused-rank')]);
  assert.equal(refused.status, 1); assert.match(refused.stderr, /MEMORY_V3_POLICY_BINDING/);
  assert.deepEqual(readFileSync(join(original, 'prepared.json')), preparedBytes);
});

function qwenNumbers(data: PreparedRetrieval): RetrievalV3Bank {
  const original = bank(data);
  return { ...original, binding: { ...original.binding, encoder: 'qwen', modelId: 'Qwen/Qwen3-Embedding-0.6B',
    revision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', representation: 'QWEN3_INSTRUCT_LAST_NONPAD_FIRST384_FP16_F32L2_512',
    qwenVectorBankLoaderSha256: pin }, receipt: { ...original.receipt, launcherIndexSha256: pin, launcherResultSha256: pin } };
}
function pairEvidence(preparation: MemoryRerankPreparation): MemoryRerankScores {
  const raw = new Map<string, number>(), context = new Map<string, number>();
  for (const pair of preparation.pairs) {
    const target = pair.queryId.split('-').at(-1);
    const score = target === 'none' ? -10 : pair.memoryId === target ? 10 : 1;
    raw.set(pair.pairId, score); context.set(pair.pairId, score);
  }
  return { binding: { workerSha256: pin, modelManifestSha256: pin, model: MEMORY_RERANK_MODEL,
    template: MEMORY_RERANK_TEMPLATE, recipe: MEMORY_RERANK_RECIPE }, reportStatus: 'complete',
    receipt: { inputSha256: preparation.plan.pairsSha256, reportSha256: pin, outputSha256: pin },
    scores: { raw, context }, windows: { raw: new Map(), context: new Map() } };
}
// Synthetic byte receipts exercise the real loader, without importing a tokenizer or running a model.
function rerankerReceipt(preparation: MemoryRerankPreparation, mutate?: (value: {
  inputRows: unknown[]; scoreRows: unknown[]; report: Record<string, unknown>;
}) => void, truncated = false) {
  const root = directory(), outputDirectory = join(root, 'reranker'); mkdirSync(outputDirectory);
  const modelManifestPath = join(root, 'model-manifest.json');
  const files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors']
    .map(path => ({ path, bytes: 1, sha256: pin }));
  save(modelManifestPath, { format: 'memory-bge-reranker-artifacts-v1', ...MEMORY_RERANK_MODEL, files });
  const modelManifestSha256 = sha(readFileSync(modelManifestPath)), evidence = pairEvidence(preparation);
  const inputRows: unknown[] = [...preparation.pairs];
  const scoreRows: unknown[] = (['raw', 'context'] as const).flatMap(arm => preparation.pairs.map(pair => ({
    pairId: pair.pairId, arm, score: evidence.scores[arm].get(pair.pairId)! })));
  const tokenization = (['raw', 'context'] as const).flatMap(arm => preparation.pairs.map(pair => {
    const end = truncated ? 2 : Array.from(pair.statement).length, window = Array.from(pair.statement).slice(0, end).join('');
    const bodyTokensUsed = truncated ? 2 : 3, queryTokens = arm === 'raw' ? 3 : 31, documentTokens = arm === 'raw' ? bodyTokensUsed : 40;
    return { pairId: pair.pairId, queryId: pair.queryId, memoryId: pair.memoryId, revision: 1, arm,
      status: 'scored', reason: null, bodyStatus: 'present', bodyBytes: Buffer.byteLength(pair.statement), bodySha256: sha(pair.statement),
      queryTokensOriginal: 3, bodyTokensOriginal: truncated ? 500 : 3, bodyTokensUsed,
      bodyWindowEndCodePoints: end, bodyWindowBytes: Buffer.byteLength(window), bodyWindowSha256: sha(window), bodyTruncated: truncated,
      queryTokens, documentTokens, pairTokens: queryTokens + documentTokens + 4, paddingTokens: 1024 - queryTokens - documentTokens - 4,
      queryMetadataTokens: arm === 'raw' ? 0 : 29, documentMetadataTokens: arm === 'raw' ? 0 : 39 };
  }));
  const report: Record<string, unknown> = { format: 'memory-bge-reranker-report-v1', status: 'complete', error: null, workerSha256: pin,
    template: MEMORY_RERANK_TEMPLATE, recipe: MEMORY_RERANK_RECIPE,
    model: { ...MEMORY_RERANK_MODEL, manifestSha256: modelManifestSha256, files }, input: {}, output: {},
    execution: { forwardCalls: preparation.pairs.length, batchSizes: preparation.pairs.map(() => 2), elapsedSeconds: 0.01,
      peakAllocatedBytes: 1024, peakReservedBytes: 2048 }, tokenization };
  mutate?.({ inputRows, scoreRows, report });
  const inputPath = join(root, 'pairs.jsonl'), outputPath = join(outputDirectory, 'scores.jsonl');
  const write = (path: string, values: readonly unknown[]) => writeFileSync(path,
    values.length ? values.map(row => JSON.stringify(row)).join('\n') + '\n' : '', { flag: 'wx' });
  write(inputPath, inputRows); write(outputPath, scoreRows);
  const input = readFileSync(inputPath), output = readFileSync(outputPath);
  report.input = { sha256: sha(input), bytes: input.length, pairs: inputRows.length };
  report.output = { sha256: sha(output), bytes: output.length, rows: scoreRows.length };
  save(join(outputDirectory, 'report.json'), report);
  const args = { inputPath, inputSha256: sha(input), outputDirectory, reportSha256: sha(readFileSync(join(outputDirectory, 'report.json'))),
    workerSha256: pin, modelManifestPath, modelManifestSha256 };
  return { root, args, report, scores: () => loadMemoryRerankScores(preparation, args) };
}

test('reranker timestamp loader preserves timezone offsets and fractional milliseconds', () => {
  for (const createdAt of ['2026-01-17T19:42:00+08:00', '2026-01-17T01:42:00-10:00',
    '2026-01-17T19:42:00.1+08:00', '2026-01-17T19:42:00.12+08:00',
    '2026-01-17T19:42:00.123+08:00', '2024-02-29T23:59:59Z', '2026-01-17T19:42:00.123Z']) {
    const data = prepareRetrieval(memories.map(row => ({ ...row, createdAt })), queries, 'full', snapshot,
      { memoriesSha256: pin, queriesSha256: pin });
    const preparation = prepareMemoryRerank(data, qwenNumbers(data), pin), fixture = rerankerReceipt(preparation);
    const originalInput = readFileSync(fixture.args.inputPath), scores = fixture.scores();
    assert.equal(scores.reportStatus, 'complete');
    assert.equal(scores.scores.raw.size, preparation.pairs.length);
    assert.equal(scores.scores.context.size, preparation.pairs.length);
    assert(preparation.pairs.every(pair => pair.createdAt === createdAt));
    assert.deepEqual(readFileSync(fixture.args.inputPath), originalInput);
  }
});

test('reranker timestamp loader rejects invalid calendar, clock and offset fields', () => {
  const data = prepared(), preparation = prepareMemoryRerank(data, qwenNumbers(data), pin);
  for (const createdAt of ['2026-02-29T19:42:00+08:00', '2026-02-30T19:42:00Z',
    '2026-01-17T24:00:00+08:00', '2026-01-17T19:42:60+08:00',
    '2026-01-17T19:42:00+24:00', '2026-01-17T19:42:00+08:60',
    '2026-01-17T19:42:00.1234+08:00', '2026-01-17T19:42:00', 'not-a-date']) {
    const fixture = rerankerReceipt(preparation, ({ inputRows }) => {
      inputRows[0] = { ...(inputRows[0] as Record<string, unknown>), createdAt };
    });
    assert.throws(() => fixture.scores(), /MEMORY_V3_RERANK_PAIR$/);
  }
});

test('reranker timestamp loader keeps exact input binding for equivalent instants', () => {
  const data = prepareRetrieval(memories.map(row => ({ ...row, createdAt: '2026-01-17T19:42:00+08:00' })),
    queries, 'full', snapshot, { memoriesSha256: pin, queriesSha256: pin });
  const preparation = prepareMemoryRerank(data, qwenNumbers(data), pin);
  const fixture = rerankerReceipt(preparation, ({ inputRows }) => {
    inputRows[0] = { ...(inputRows[0] as Record<string, unknown>), createdAt: '2026-01-17T11:42:00.000Z' };
  });
  assert.throws(() => fixture.scores(), /MEMORY_V3_RERANK_PAIR_COVERAGE$/);
});

test('shared signed-score calibration retains hybrid equivalence and rejects invalid observations before division', () => {
  const observations = [{ top: -1, gap: 1, answerable: true, correct: true },
    { top: -2, gap: 0.5, answerable: true, correct: true }, { top: -3, gap: 0.2, answerable: false, correct: false }];
  const calibrated = calibrateMemoryRankObservations(observations, options);
  assert.equal(calibrated.status, 'QUALIFIED'); assert.equal(calibrated.minimumTopScore, -2); assert.equal(calibrated.minimumGap, 0.5);
  assert.deepEqual(calibrated.counts, { queries: 3, answerable: 2, unanswerable: 1, accepted: 2, correctTop: 2, wrongTop: 0,
    rejectedUnanswerable: 1, correctAnswerableCoverage: 1, noAnswerRejection: 1, wrongTopRate: 0 });
  for (const bad of [{ ...observations[0]!, top: NaN }, { ...observations[0]!, gap: -1 },
    { ...observations[0]!, top: null }, { ...observations[0]!, answerable: false }, { ...observations[0]!, gap: Infinity }])
    assert.throws(() => calibrateMemoryRankObservations([bad, observations[2]!], options), /CALIBRATION_OBSERVATIONS/);
  assert.throws(() => calibrateMemoryRankObservations([observations[0]!], options), /CALIBRATION_CLASSES/);
  assert.throws(() => calibrateMemoryRankObservations(observations, { ...options, minimumAnswerableCoverage: 0 }), /CALIBRATION_OPTIONS/);
  const data = prepared(), vectors = bank(data), fitted = fitMemoryRetrievalV3(data, vectors, labels(data), options);
  for (const mode of ['dense', 'lexical', 'hybrid'] as const) {
    const ranked = rankMemoryRetrievalV3(data, vectors, mode, fitted.artifact);
    const actual = ranked.diagnostics.filter(row => row.queryId.startsWith('calibration-')).map(row => ({
      top: row.topScore, gap: row.scoreGap ?? 0, answerable: !row.queryId.endsWith('none'),
      correct: row.ranked[0]?.ref.id === row.queryId.split('-').at(-1) }));
    assert.deepEqual(calibrateMemoryRankObservations(actual, options), fitted.artifact.policy.calibration[mode]);
  }
});

test('rerank candidates are a bounded true full-pool union and each native view keeps its original grant and empty row', () => {
  const source = Array.from({ length: 41 }, (_, i) => ({ ...memory('D' + i, null, null), statement: i >= 20 && i < 40 ? 'needle' : 'background' }));
  const q: PublicQuery[] = [{ queryId: 'q1', lang: 'en', text: 'needle', asOf: '2026-12-31' }];
  const full = prepareRetrieval(source, q, 'full', snapshot, { memoriesSha256: pin, queriesSha256: pin });
  const vectors = qwenNumbers(full), numeric = new Map(vectors.vectors);
  for (let i = 20; i < 41; i++) numeric.set('m:D' + i, [0, 1, ...new Array<number>(382).fill(0)]);
  const preparedPairs = prepareMemoryRerank(full, { ...vectors, vectors: numeric }, pin), row = preparedPairs.plan.queries[0]!;
  assert.equal(row.eligibleCount, 41); assert.equal(row.candidates.length, 40); assert.equal(preparedPairs.pairs.length, 40);
  assert.deepEqual(row.candidates.map(candidate => candidate.memoryId), Array.from({ length: 40 }, (_, i) => 'D' + i));
  assert.deepEqual(rankMemoryRerank(preparedPairs, 'qwen-union').results[0]!.ranked, Array.from({ length: 10 }, (_, i) => 'D' + i));
  assert.deepEqual(rankMemoryRerank(preparedPairs, 'rrf').results[0]!.ranked, ['D0', 'D20', 'D1', 'D21', 'D2', 'D22', 'D3', 'D23', 'D4', 'D24']);
  assert.equal(row.candidates[0]!.rrf, 1 / 61); assert.equal(row.candidates[20]!.rrf, 1 / 61);
  assert.equal(preparedPairs.pairs[0]!.pairId, sha(JSON.stringify(['q1', 'D0', 1])));
  assert.equal(preparedPairs.pairs[0]!.asOf, '2026-12-31'); assert.equal(preparedPairs.plan.snapshotAsOfMs, Date.parse(snapshot));
  assert.deepEqual(Object.keys(preparedPairs.pairs[0]!), ['pairId', 'queryId', 'memoryId', 'revision', 'queryText', 'asOf', 'statement', 'kind', 'createdAt', 'validFrom', 'validTo']);
  const native = prepareRetrieval(source, [{ ...q[0]!, grant: ['D0', 'D20'] }, { ...q[0]!, queryId: 'q2', grant: [] }], 'native4', snapshot,
    { memoriesSha256: pin, queriesSha256: pin });
  numeric.set('q:q2', unit()); const nativePairs = prepareMemoryRerank(native, { ...vectors, vectors: numeric }, pin);
  assert.deepEqual(nativePairs.plan.queries.map(value => value.candidates.length), [2, 0]);
  assert.deepEqual(nativePairs.pairs, preparedPairs.pairs.filter(pair => pair.memoryId === 'D0' || pair.memoryId === 'D20'));
  assert.deepEqual(rankMemoryRerank(nativePairs, 'rrf').results[1], { queryId: 'q2', ranked: [], abstain: true });
  assert.throws(() => prepareMemoryRerank(full, bank(full), pin), /RERANK_ENCODER/);
});

test('actual logits rerank the same pool, tie by RRF, and calibrate without fitting weights or reading fit answers', () => {
  const data = prepared(), vectors = qwenNumbers(data), preparation = prepareMemoryRerank(data, vectors, pin), evidence = pairEvidence(preparation);
  const fitted = calibrateMemoryRerank(data, vectors, pin, labels(data), options, evidence);
  assert.equal(fitted.report.optimizerSteps, 0); assert.equal(fitted.report.calibrationQueries, 3);
  assert.equal(fitted.artifact.calibration.raw.status, 'QUALIFIED'); assert.equal(fitted.artifact.calibration.context.status, 'QUALIFIED');
  assert.equal(fitted.artifact.calibration['qwen-union'].status, 'NO_QUALIFIED_POLICY');
  const result = rankMemoryRerank(preparation, 'raw', evidence, fitted.artifact);
  assert.deepEqual(result.calibratedResults.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  assert.deepEqual(result.results[1]!.ranked, ['new', 'old']); assert.deepEqual(result.results[2]!.ranked, ['old', 'new']);
  const changedLabels = labels(data);
  changedLabels.examples = changedLabels.examples.map(row => row.partition === 'fit' ? { ...row, relevantMemoryIds: [] } : row);
  assert.deepEqual(calibrateMemoryRerank(data, vectors, pin, changedLabels, options, evidence).artifact.calibration, fitted.artifact.calibration);
  const oneMissing = new Map(evidence.scores.raw); oneMissing.delete(preparation.pairs[0]!.pairId);
  const partial: MemoryRerankScores = { ...evidence, reportStatus: 'partial', scores: { ...evidence.scores, raw: oneMissing } };
  const incomplete = calibrateMemoryRerank(data, vectors, pin, labels(data), options, partial);
  assert.equal(incomplete.artifact.calibration.raw.status, 'INCOMPLETE'); assert.equal(incomplete.artifact.calibration.context.status, 'QUALIFIED');
  const unqualified = rankMemoryRerank(preparation, 'raw', partial, fitted.artifact);
  assert.equal(unqualified.status, 'INCOMPLETE'); assert.equal(unqualified.results.length, queries.length);
  assert.ok(unqualified.calibratedResults.every(row => row.abstain));
  assert.throws(() => rankMemoryRerank(preparation, 'raw', { ...evidence, binding: { ...evidence.binding, workerSha256: sha('changed worker') } }, fitted.artifact), /RERANK_POLICY_WORKER/);
});

test('shortlist misses remain answerable errors and full/native policies cannot silently change pools', () => {
  const source = [...memories, ...Array.from({ length: 40 }, (_, i) => memory('filler-' + i, null, null)), memory('far-away', null, null)];
  const data = prepareRetrieval(source, queries, 'full', snapshot, { memoriesSha256: pin, queriesSha256: pin }), vectors = qwenNumbers(data);
  const preparation = prepareMemoryRerank(data, vectors, pin), evidence = pairEvidence(preparation), projected = labels(data);
  projected.examples = projected.examples.map(row => row.queryId.endsWith('new') ? { ...row, relevantMemoryIds: ['far-away'] } : row);
  assert.ok(preparation.pairs.every(pair => pair.memoryId !== 'far-away'));
  const fit = calibrateMemoryRerank(data, vectors, pin, projected, options, evidence);
  assert.equal(fit.artifact.calibration.raw.status, 'NO_QUALIFIED_POLICY');
  assert.deepEqual(fit.report.feasibility.raw, { queries: 3, answerable: 2, unanswerable: 1, correctTopWithoutRejection: 1,
    maximumCorrectAnswerableCoverage: 0.5, requiredCorrectTop: 2, failureReason: 'RANKING_CEILING' });
  const native = prepared('native4'), nativePreparation = prepareMemoryRerank(native, qwenNumbers(native), pin);
  assert.throws(() => rankMemoryRerank(nativePreparation, 'qwen-union', undefined, fit.artifact), /MEMORY_V3_(?:FIELDS|RERANK_POLICY_POOL)$/);
  const outside = labels(native); outside.examples[0]!.relevantMemoryIds = ['far-away'];
  assert.throws(() => calibrateMemoryRerank(native, qwenNumbers(native), pin, outside, options), /RERANK_LABEL_OUTSIDE_POOL/);
});

test('worker receipts bind original Unicode prefixes and allow real retokenization without additive token assumptions', () => {
  const data = prepareRetrieval(memories.map(row => ({ ...row, statement: '甲😀尾  ' })), queries, 'full', snapshot,
    { memoriesSha256: pin, queriesSha256: pin }), preparation = prepareMemoryRerank(data, qwenNumbers(data), pin);
  const whole = rerankerReceipt(preparation), truncated = rerankerReceipt(preparation, undefined, true);
  assert.equal(whole.scores().scores.raw.size, preparation.pairs.length); assert.equal(truncated.scores().scores.context.size, preparation.pairs.length);
  assert.equal(truncated.scores().windows.raw.get(preparation.pairs[0]!.pairId)!.bodyWindowSha256, sha('甲😀'));
  const cases: Array<[(value: { report: Record<string, unknown> }) => void, RegExp]> = [
    [({ report }) => { (report.tokenization as Record<string, unknown>[])[0]!.bodyWindowEndCodePoints = 3; }, /RERANK_WINDOW/],
    [({ report }) => { const t = (report.tokenization as Record<string, unknown>[])[0]!;
      t.bodyWindowEndCodePoints = 2; t.bodyWindowBytes = Buffer.byteLength('甲😀'); t.bodyWindowSha256 = sha('甲😀'); }, /RERANK_FULL_WINDOW/],
    [({ report }) => { (report.tokenization as Record<string, unknown>[])[0]!.queryTokensOriginal = 385; }, /RERANK_TOKEN_BUDGET/],
    [({ report }) => { report.recipe = { ...MEMORY_RERANK_RECIPE, device: 'cuda:00' }; }, /RERANK_RECIPE/],
    [({ report }) => { report.template = { ...MEMORY_RERANK_TEMPLATE, sha256: pin }; }, /RERANK_TEMPLATE/],
  ];
  for (const [mutate, expected] of cases) assert.throws(() => rerankerReceipt(preparation, mutate).scores(), expected);
  assert.throws(() => rerankerReceipt(preparation, ({ report }) => {
    const token = (report.tokenization as Record<string, unknown>[])[preparation.pairs.length]!;
    token.bodyWindowEndCodePoints = 1; token.bodyWindowBytes = Buffer.byteLength('甲'); token.bodyWindowSha256 = sha('甲');
  }, true).scores(), /RERANK_SHARED_WINDOW/);
});

test('pair and score coverage reject conflicting duplicates, extra labels, non-float32 values and counterfeit complete reports', () => {
  const data = prepared(), preparation = prepareMemoryRerank(data, qwenNumbers(data), pin);
  const mutations: Array<[(value: { inputRows: unknown[]; scoreRows: unknown[]; report: Record<string, unknown> }) => void, RegExp]> = [
    [({ inputRows }) => { inputRows.push(inputRows[0]); }, /RERANK_DUPLICATE_PAIR/],
    [({ inputRows }) => { inputRows[0] = { ...(inputRows[0] as Record<string, unknown>), asOf: '2026-12-30' }; }, /RERANK_PAIR_COVERAGE/],
    [({ inputRows }) => { inputRows[0] = { ...(inputRows[0] as Record<string, unknown>), gold_groups: [] }; }, /FIELDS/],
    [({ scoreRows }) => { [scoreRows[0], scoreRows[1]] = [scoreRows[1], scoreRows[0]]; }, /RERANK_SCORE_ORDER/],
    [({ scoreRows }) => { scoreRows[0] = { ...(scoreRows[0] as Record<string, unknown>), score: 0.1 }; }, /RERANK_SCORE/],
    [({ scoreRows }) => { scoreRows.pop(); }, /RERANK_TOKEN_SCORE/],
    [({ report }) => { (report.execution as Record<string, unknown>).forwardCalls = 0; }, /RERANK_EXECUTION/],
    [({ report }) => { (report.execution as Record<string, unknown>).peakAllocatedBytes = null; }, /RERANK_COMPLETE/],
  ];
  for (const [mutate, expected] of mutations) assert.throws(() => rerankerReceipt(preparation, mutate).scores(), expected);
  const partial = rerankerReceipt(preparation, ({ scoreRows, report }) => {
    scoreRows.shift(); const token = (report.tokenization as Record<string, unknown>[])[0]!; token.status = 'not_run'; token.reason = 'finite developer interruption';
    report.status = 'partial'; report.error = 'finite developer interruption';
  }).scores();
  assert.equal(partial.scores.raw.size, preparation.pairs.length - 1);
  assert.equal(calibrateMemoryRerank(data, qwenNumbers(data), pin, labels(data), options, partial).artifact.calibration.raw.status, 'INCOMPLETE');
});

test('one deduplicated worker input serves different views without replacing query denominators by pair counts', () => {
  const full = prepared(), fullPairs = prepareMemoryRerank(full, qwenNumbers(full), pin), fixture = rerankerReceipt(fullPairs);
  const native: PreparedRetrieval = { ...full, pool: 'native4', queries: full.queries.map((query, i) => ({ ...query, grant: i % 2 ? [] : ['old'] })) };
  const nativePairs = prepareMemoryRerank(native, qwenNumbers(native), pin);
  const scores = loadMemoryRerankScores(nativePairs, fixture.args), result = rankMemoryRerank(nativePairs, 'raw', scores);
  assert.equal(fullPairs.pairs.length, 12); assert.equal(nativePairs.pairs.length, 3); assert.equal(result.results.length, 6);
  assert.deepEqual(result.results.map(row => row.ranked), [['old'], [], ['old'], [], ['old'], []]);
  assert.equal(result.status, 'complete'); assert.equal(result.diagnostics.filter(row => row.candidateCount === 0).length, 3);
});

test('new rerank CLI prepares safe pairs, consumes real score files, calibrates all arms and preserves partial evidence', () => {
  const fixture = qwenReceipt(), root = fixture.root, memoryPath = join(root, 'rerank-memories.jsonl'), queryPath = join(root, 'rerank-queries.jsonl');
  lines(memoryPath, fixture.sourceMemories.map(row => ({ ...row, createdAt: '2026-01-17T19:42:00+08:00' })));
  lines(queryPath, fixture.native.queries.slice(0, 6));
  const run = (entry: string, args: readonly string[]) => spawnSync(process.execPath, [entry, ...args], { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const original = join(root, 'rerank-original');
  assert.equal(run(originalScript, ['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'native4',
    '--snapshot-as-of', snapshot, '--output-dir', original]).status, 0);
  const preparedBytes = readFileSync(join(original, 'prepared.json')), preparedSha256 = sha(preparedBytes);
  const data = loadMemoryRetrievalV3Prepared(original, preparedSha256), vectors = loadMemoryRetrievalV3Bank(data, 'qwen', fixture.manifest, fixture.manifestSha256);
  const preparation = prepareMemoryRerank(data, vectors, preparedSha256);
  assert(preparation.pairs.every(pair => pair.createdAt === '2026-01-17T19:42:00+08:00'));
  const common = ['--encoder', 'qwen', '--prepared', original, '--prepared-sha256', preparedSha256,
    '--vectors-manifest', fixture.manifest, '--vectors-manifest-sha256', fixture.manifestSha256];
  const pairDirectory = join(root, 'pair-preparation'), prepareArgs = ['prepare-rerank', ...common, '--output-dir', pairDirectory];
  const prep = run(script, prepareArgs); assert.equal(prep.status, 0, prep.stderr);
  const pairsBytes = readFileSync(join(pairDirectory, 'pairs.jsonl'));
  assert.equal(sha(pairsBytes), preparation.plan.pairsSha256);
  assert.deepEqual(JSON.parse(readFileSync(join(pairDirectory, 'plan.json'), 'utf8')), preparation.plan);
  assert.equal(run(script, prepareArgs).status, 1, 'existing output must be refused');
  const neural = rerankerReceipt(preparation), labelPath = join(root, 'rerank-labels.json'), optionPath = join(root, 'rerank-options.json');
  save(labelPath, labels(data)); save(optionPath, options);
  const plan = ['--plan', join(pairDirectory, 'plan.json'), '--plan-sha256', sha(readFileSync(join(pairDirectory, 'plan.json')))];
  const worker = (args: typeof neural.args) => ['--worker-input', args.inputPath, '--worker-input-sha256', args.inputSha256,
    '--worker-output', args.outputDirectory, '--worker-report-sha256', args.reportSha256, '--reranker-worker-sha256', args.workerSha256,
    '--model-manifest', args.modelManifestPath, '--model-manifest-sha256', args.modelManifestSha256];
  const supervision = ['--labels', labelPath, '--labels-sha256', sha(readFileSync(labelPath)),
    '--fit-options', optionPath, '--fit-options-sha256', sha(readFileSync(optionPath))];
  const calDir = join(root, 'rerank-calibration');
  const cal = run(script, ['calibrate-rerank', ...common, ...plan, ...worker(neural.args), ...supervision, '--output-dir', calDir]);
  assert.equal(cal.status, 0, cal.stderr);
  const policyPath = join(calDir, 'policy.json'), rankDir = join(root, 'rerank-context');
  const ranked = run(script, ['rank-rerank', ...common, ...plan, ...worker(neural.args), '--arm', 'context',
    '--policy', policyPath, '--policy-sha256', sha(readFileSync(policyPath)), '--output-dir', rankDir]);
  assert.equal(ranked.status, 0, ranked.stderr);
  const output = readFileSync(join(rankDir, 'calibrated-results.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { ranked: string[] });
  assert.deepEqual(output.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  const result = JSON.parse(readFileSync(join(rankDir, 'result.json'), 'utf8')) as Record<string, unknown>;
  assert.equal(result.resultsRole, 'PRE_REJECTION_RANKING_NOT_QUALIFICATION'); assert.equal(result.queries, 6);
  const partial = rerankerReceipt(preparation, ({ scoreRows, report }) => {
    scoreRows.pop(); const token = (report.tokenization as Record<string, unknown>[]).at(-1)!;
    token.status = 'failed'; token.reason = 'developer failed forward'; report.status = 'partial'; report.error = 'developer failed forward';
  }), partialDir = join(root, 'rerank-partial');
  const partialRun = run(script, ['calibrate-rerank', ...common, ...plan, ...worker(partial.args), ...supervision, '--output-dir', partialDir]);
  assert.equal(partialRun.status, 2, partialRun.stderr);
  const partialResult = JSON.parse(readFileSync(join(partialDir, 'result.json'), 'utf8')) as { status: string; qualification: Record<string, string> };
  assert.equal(partialResult.status, 'partial'); assert.equal(partialResult.qualification.context, 'INCOMPLETE');
  assert.equal(partialResult.qualification.raw, 'QUALIFIED');
  assert.deepEqual(readFileSync(join(original, 'prepared.json')), preparedBytes);
});
