import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { prepareRetrieval, retrievalEmbeddingInput } from '../scripts/memory-retrieval-eval.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery } from '../scripts/memory-retrieval-eval.ts';
import { loadMemoryRetrievalV3Prepared, loadMemoryRetrievalV3Bank, prepareMemoryRerank, loadMemoryRerankScores,
  fitMemoryRerankFusionV3, rankMemoryRerankFusionV3, MEMORY_RERANK_MODEL, MEMORY_RERANK_TEMPLATE, MEMORY_RERANK_RECIPE } from '../scripts/memory-retrieval-eval-v3.ts';
import type { RetrievalV3Bank, MemoryRerankPreparation, MemoryRerankScores } from '../scripts/memory-retrieval-eval-v3.ts';
import { FUSION_ABLATIONS, FUSION_FEATURES, FUSION_RECIPE, fusionCues, fusionMask, fusionFeatures, fusionNormalization,
  fusionTrainingRows, fusionObjective, fitMemoryRerankFusion, rankFusionQuery, checkedFusionModel } from '../src/memory-rerank-fusion.ts';
import type { FusionCandidate, FusionExample, FusionModel } from '../src/memory-rerank-fusion.ts';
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

const candidate = (memoryId: string, values: Partial<FusionCandidate> = {}): FusionCandidate => ({
  memoryId, statement: 'a retained statement', language: 'en', createdAtMs: Date.parse('2026-01-17T19:42:00+08:00'),
  validFromDay: null, validToDay: null, rawLogit: 2, contextLogit: 4, denseScore: 0.5, lexicalRank: null, rrf: 0.02, ...values });
const example = (queryId: string, values: Partial<FusionExample> = {}): FusionExample => ({
  queryId, text: 'now and before, not missing', language: 'en', snapshotAsOfMs: Date.parse(snapshot),
  referenceDay: Date.parse('2026-01-20T00:00:00Z') / 86400000,
  candidates: [candidate('yes'), candidate('no', { rawLogit: -2, contextLogit: -3, denseScore: -0.2, language: 'ja' })],
  familyId: queryId, partition: 'fit', relevantMemoryIds: ['yes'], ...values });
const identity = { count: 1, mean: [0, 0, 0], scale: [1, 1, 1] };
function handModel(coefficients: readonly number[], ablation: FusionModel['ablation'] = 'FULL'): FusionModel {
  return { format: 'memory-rerank-fusion-head-v1', scoreDomain: 'LINEAR_LOGIT', features: FUSION_FEATURES,
    recipe: FUSION_RECIPE, ablation, normalization: identity, coefficients };
}
const close = (actual: number, expected: number, tolerance = 1e-9) => assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' != ' + expected);

test('19 features distinguish snapshot age from query day, keep unknown time masked, and recognize multilingual observable cues', () => {
  const query = example('q'), item = candidate('m', { language: 'ja', lexicalRank: 2, validFromDay: query.referenceDay + 4, validToDay: query.referenceDay - 9 });
  const f = fusionFeatures(query, item, identity), norm = Math.log1p(36525);
  assert.equal(f.length, 19); assert.deepEqual(f.slice(0, 9), [1, 2, 4, 0.5, 1 / 62, 2, 2, 2, 2]);
  const t = [-Math.log1p((query.snapshotAsOfMs - item.createdAtMs) / 86400000) / norm, 1, 1, Math.log1p(4) / norm, Math.log1p(9) / norm];
  f.slice(9, 14).forEach((value, i) => close(value, t[i]!));
  assert.deepEqual(f.slice(14), f.slice(9, 14));
  assert.equal(item.createdAtMs, Date.parse('2026-01-17T11:42:00Z'));
  const unknown = fusionFeatures(query, candidate('unknown'), identity);
  assert.deepEqual(unknown.slice(10, 14), [0, 0, 0, 0]);
  assert.equal(fusionFeatures({ ...query, referenceDay: query.referenceDay - 100 }, item, identity)[9], f[9]);
  assert.equal(fusionFeatures(query, { ...item, createdAtMs: query.snapshotAsOfMs + 1 }, identity)[9], -0);
  assert.deepEqual(fusionCues({ text: '最新、以前、不明', language: 'zh' }, item), [1, 1, 1, 1]);
  assert.deepEqual(fusionCues({ text: '現在、その時、ない', language: 'ja' }, item), [1, 1, 1, 0]);
  assert.deepEqual(fusionCues({ text: 'ＮＯＷ was, isn’t', language: 'en' }, item), [1, 1, 1, 1]);
  assert.deepEqual(fusionCues({ text: 'snow beforehand noteworthy', language: 'unknown' }, candidate('m')), [0, 0, 0, 0]);
});

test('fit-only population normalization sees all candidates before fixed hard-negative selection', () => {
  const query = example('fit', { relevantMemoryIds: ['n0'], candidates: Array.from({ length: 40 }, (_, i) =>
    candidate('n' + i, { rawLogit: i, contextLogit: i, denseScore: 0.5 })) });
  const calibration = example('cal', { partition: 'calibration', candidates: [candidate('x', { rawLogit: 1e6 })] });
  const stats = fusionNormalization([query, calibration])!;
  assert.equal(stats.count, 40); close(stats.mean[0]!, 19.5); close(stats.scale[0]!, Math.sqrt(133.25));
  assert.equal(stats.scale[2], 1);
  const rows = fusionTrainingRows([query, calibration], stats);
  assert.equal(rows.length, 33); assert.equal(rows[0]!.memoryId, 'n0'); assert.equal(rows[1]!.memoryId, 'n39');
  assert.equal(rows.at(-1)!.memoryId, 'n8'); close(rows.reduce((sum, row) => sum + row.weight, 0), 1);
});

test('query-balanced BCE retains single-class, missing-positive and empty-query denominators', () => {
  const positive = example('positive', { candidates: [candidate('yes'), candidate('yes2')], relevantMemoryIds: ['yes', 'yes2'] });
  const missing = example('missing', { relevantMemoryIds: ['outside-shortlist'] }), empty = example('empty', { candidates: [] });
  const stats = fusionNormalization([positive, missing, empty])!, rows = fusionTrainingRows([positive, missing, empty], stats);
  assert.equal(rows.filter(row => row.queryId === 'positive').reduce((n, row) => n + row.weight, 0), 1);
  assert.equal(rows.filter(row => row.queryId === 'missing').reduce((n, row) => n + row.weight, 0), 1);
  assert.ok(rows.filter(row => row.queryId === 'positive').every(row => row.target === 1));
  assert.ok(rows.filter(row => row.queryId === 'missing').every(row => row.target === 0));
  const weights = new Array<number>(19).fill(0);
  close(fusionObjective(weights, rows, 3, 'FULL').loss, Math.log(2) * 2 / 3);
  const fitted = fitMemoryRerankFusion([positive, missing, empty], 'FULL');
  assert.equal(fitted.report.queries, 3); assert.equal(fitted.report.emptyQueries, 1); assert.equal(fitted.report.missingRelevantCandidate, 2);
  assert.equal(fitted.oof.rows.length, 3); assert.equal(fitted.oof.rows.find(row => row.queryId === 'empty')!.answerable, true);
});

test('analytic weighted BCE plus non-bias L2 gradient matches finite differences in every ablation', () => {
  const data = [example('a'), example('b', { text: 'formerly today', relevantMemoryIds: [] })];
  const stats = fusionNormalization(data)!, rows = fusionTrainingRows(data, stats), coefficients = FUSION_FEATURES.map((_, i) => (i - 8) / 23);
  for (const ablation of FUSION_ABLATIONS) {
    const analytic = fusionObjective(coefficients, rows, data.length, ablation), epsilon = 1e-5;
    for (let i = 0; i < coefficients.length; i++) {
      const plus = [...coefficients], minus = [...coefficients]; plus[i]! += epsilon; minus[i]! -= epsilon;
      const numerical = (fusionObjective(plus, rows, data.length, ablation).loss - fusionObjective(minus, rows, data.length, ablation).loss) / (2 * epsilon);
      close(analytic.gradient[i]!, numerical, 1e-8);
    }
  }
  const extreme = handModel([1000, ...new Array<number>(18).fill(0)]);
  assert.ok(Number.isFinite(fusionObjective(extreme.coefficients, rows, 2, 'FULL').loss));
});

test('every ablation trains exactly 200 deterministic steps and disabled parameters stay zero', () => {
  const data = [example('a'), example('b'), example('c')];
  for (const ablation of FUSION_ABLATIONS) {
    const a = fitMemoryRerankFusion(data, ablation), b = fitMemoryRerankFusion(data, ablation);
    assert.deepEqual(a, b); assert.equal(a.report.optimizerSteps, 200);
    fusionMask(ablation).forEach((enabled, i) => { if (!enabled) assert.equal(a.model!.coefficients[i], 0); });
    assert.ok(a.report.loss! < Math.log(2)); assert.equal(checkedFusionModel(a.model), a.model);
  }
  assert.throws(() => checkedFusionModel({ ...handModel(new Array<number>(19).fill(1), 'BASE_ONLY') }), /MODEL_COEFFICIENTS/);
  assert.throws(() => checkedFusionModel({ ...handModel(new Array<number>(19).fill(0)), scoreDomain: 'SIGMOID' }), /MODEL_SCHEMA/);
});

test('calibration, IDs and forbidden annotations cannot influence fitting or features', () => {
  const fit = [example('a'), example('b'), example('c')], cal = example('cal', { partition: 'calibration' });
  const a = fitMemoryRerankFusion([...fit, cal], 'FULL');
  const b = fitMemoryRerankFusion([...fit, { ...cal, text: 'different', relevantMemoryIds: [], candidates: [candidate('z', { rawLogit: 1e6 })] }], 'FULL');
  assert.deepEqual(a, b);
  const contaminated = { ...fit[0]!, queryId: 'new-query', category: 'latest', fact: 'secret', note: 'annotation', gold: ['x'], familyId: 'ignored-feature' };
  const annotatedCandidate = { ...fit[0]!.candidates[0]!, memoryId: 'new-id', category: 'different', fact: 'other', note: 'other', gold: true };
  assert.deepEqual(fusionFeatures(contaminated, annotatedCandidate, identity), fusionFeatures(fit[0]!, fit[0]!.candidates[0]!, identity));
  assert.throws(() => fitMemoryRerankFusion([...fit, { ...cal, familyId: 'a' }], 'FULL'), /FAMILY_LEAKAGE/);
});

test('OOF holds entire families out, recomputes statistics, and keeps missing rows with explicit insufficiency', () => {
  const data = ['c', 'a', 'b'].flatMap((family, i) => [0, 1].map(n => example(family + n, { familyId: family,
    candidates: [candidate('yes', { rawLogit: i * 100 + n })] })));
  const result = fitMemoryRerankFusion(data, 'FULL');
  assert.equal(result.oof.status, 'COMPLETE'); assert.equal(result.oof.rows.length, 6);
  for (const fold of result.oof.folds) {
    assert.ok(fold.heldFamilies.every(f => !fold.trainFamilies.includes(f)));
    assert.deepEqual(fold.normalization, fusionNormalization(data.filter(row => fold.trainFamilies.includes(row.familyId))));
  }
  assert.equal(result.oof.rows.find(row => row.familyId === 'a')!.fold, 0);
  const altered = data.map(row => row.familyId === 'a' ? { ...row, candidates: [candidate('yes', { rawLogit: 1e5 })] } : row);
  assert.deepEqual(fitMemoryRerankFusion(altered, 'FULL').oof.folds[0]!.normalization, result.oof.folds[0]!.normalization);
  const insufficient = fitMemoryRerankFusion([example('only')], 'FULL');
  assert.ok(insufficient.model); assert.equal(insufficient.oof.status, 'INSUFFICIENT_OOF');
  assert.equal(insufficient.oof.rows[0]!.status, 'INSUFFICIENT_FAMILIES'); assert.deepEqual(insufficient.oof.rows[0]!.ordered, []);
  const empty = fitMemoryRerankFusion([example('a', { candidates: [] })], 'FULL');
  assert.equal(empty.model, null); assert.equal(empty.report.status, 'INSUFFICIENT_FIT'); assert.equal(empty.oof.rows.length, 1);
});

test('fusion can promote a candidate below both arm top1s and retains every candidate with original tie order', () => {
  const weights = new Array<number>(19).fill(0); weights[1] = weights[2] = 1;
  const query = example('q', { candidates: [candidate('raw', { rawLogit: 10, contextLogit: 0 }),
    candidate('context', { rawLogit: 0, contextLogit: 10 }), candidate('both', { rawLogit: 6, contextLogit: 6 })] });
  assert.deepEqual(rankFusionQuery(query, handModel(weights)).ordered.map(row => row.memoryId), ['both', 'raw', 'context']);
  const tied = rankFusionQuery({ ...query, candidates: query.candidates.map((row, i) => ({ ...row, rrf: i === 2 ? 1 : 0 })) },
    handModel(new Array<number>(19).fill(0)));
  assert.deepEqual(tied.ordered.map(row => row.memoryId), ['both', 'raw', 'context']);
  assert.equal(rankFusionQuery({ ...query, candidates: [] }, handModel(weights)).top, null);
  const historical = example('history', { text: 'What was there before?', candidates: [candidate('expired', { validToDay: 1, rawLogit: 10 }), candidate('current')] });
  assert.equal(rankFusionQuery(historical, handModel(weights)).ordered[0]!.memoryId, 'expired', 'expired history is not hard-filtered');
});

test('v3 fusion adapter retains original grants, pair bytes, calibrated projection and strict provenance', () => {
  const data = prepared('native4'), vectors = qwenNumbers(data), prep = prepareMemoryRerank(data, vectors, pin), evidence = pairEvidence(prep);
  const fitted = fitMemoryRerankFusionV3(data, vectors, pin, labels(data), options, evidence, 'FULL', { labelsSha256: pin, fitOptionsSha256: pin });
  assert.equal(fitted.artifact.calibration.status, 'QUALIFIED');
  const ranked = rankMemoryRerankFusionV3(data, vectors, pin, evidence, fitted.artifact);
  assert.deepEqual(ranked.calibratedResults.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  assert.equal(fitted.oofResults.length, 3);
  const newBinding = { ...vectors, binding: { ...vectors.binding, consumerSha256: sha('new consumer') } };
  const changed = prepareMemoryRerank(data, newBinding, pin);
  assert.deepEqual(changed.pairs, prep.pairs); assert.equal(changed.plan.pairsSha256, prep.plan.pairsSha256);
  assert.notDeepEqual(changed.plan.binding, prep.plan.binding);
  assert.throws(() => rankMemoryRerankFusionV3(data, newBinding, pin, evidence, fitted.artifact), /FUSION_POLICY_BINDING/);
  assert.throws(() => rankMemoryRerankFusionV3(data, vectors, pin, evidence, { ...fitted.artifact, fusionSourceSha256: pin }), /FUSION_SOURCE_BINDING/);
  assert.throws(() => fitMemoryRerankFusionV3(data, vectors, pin, labels(data), { ...options, epochs: 201 }, evidence, 'FULL',
    { labelsSha256: pin, fitOptionsSha256: pin }), /FUSION_OPTIONS/);
});

test('missing cache scores prevent fitting or partial-candidate acceptance; empty calibration is explicit', () => {
  const data = prepared('native4'), vectors = qwenNumbers(data), prep = prepareMemoryRerank(data, vectors, pin), evidence = pairEvidence(prep);
  const context = new Map(evidence.scores.context); context.delete(prep.pairs[0]!.pairId);
  const partial = { ...evidence, reportStatus: 'partial' as const, scores: { ...evidence.scores, context } };
  const fitted = fitMemoryRerankFusionV3(data, vectors, pin, labels(data), options, partial, 'FULL', { labelsSha256: pin, fitOptionsSha256: pin });
  assert.equal(fitted.status, 'partial'); assert.equal(fitted.artifact.model, null); assert.equal(fitted.report.training.optimizerSteps, 0);
  assert.equal(fitted.oofResults.length, 3); assert.ok(fitted.oofResults.every(row => row.abstain));
  const label = labels(data); label.examples = label.examples.map(row => ({ ...row, relevantMemoryIds: [] }));
  const noClass = fitMemoryRerankFusionV3(data, vectors, pin, label, options, evidence, 'FULL', { labelsSha256: pin, fitOptionsSha256: pin });
  assert.ok(noClass.artifact.model); assert.equal(noClass.artifact.calibration.status, 'INSUFFICIENT_CALIBRATION');
});

test('actual fusion CLI uses original pinned synthetic bank/worker paths, emits OOF and rejects stale plans or missing worker', () => {
  const fixture = qwenReceipt(), root = fixture.root, memoryPath = join(root, 'fusion-memories.jsonl'), queryPath = join(root, 'fusion-queries.jsonl');
  lines(memoryPath, fixture.sourceMemories.map(row => ({ ...row, createdAt: '2026-01-17T19:42:00+08:00' })));
  lines(queryPath, fixture.native.queries.slice(0, 6));
  const run = (entry: string, argv: readonly string[]) => spawnSync(process.execPath, [entry, ...argv], { encoding: 'utf8', timeout: 30_000, windowsHide: true });
  const original = join(root, 'fusion-original');
  const prepare = run(originalScript, ['prepare', '--memories', memoryPath, '--queries', queryPath, '--pool', 'native4',
    '--snapshot-as-of', snapshot, '--output-dir', original]); assert.equal(prepare.status, 0, prepare.stderr);
  const preparedBytes = readFileSync(join(original, 'prepared.json')), preparedSha256 = sha(preparedBytes);
  const data = loadMemoryRetrievalV3Prepared(original, preparedSha256), vectors = loadMemoryRetrievalV3Bank(data, 'qwen', fixture.manifest, fixture.manifestSha256);
  const preparation = prepareMemoryRerank(data, vectors, preparedSha256), common = ['--encoder', 'qwen', '--prepared', original,
    '--prepared-sha256', preparedSha256, '--vectors-manifest', fixture.manifest, '--vectors-manifest-sha256', fixture.manifestSha256];
  const pairs = join(root, 'fusion-pairs'), prep = run(script, ['prepare-rerank', ...common, '--output-dir', pairs]); assert.equal(prep.status, 0, prep.stderr);
  assert.equal(sha(readFileSync(join(pairs, 'pairs.jsonl'))), preparation.plan.pairsSha256);
  const neural = rerankerReceipt(preparation), labelPath = join(root, 'fusion-labels.json'), optionPath = join(root, 'fusion-options.json');
  save(labelPath, labels(data)); save(optionPath, options);
  const plan = ['--plan', join(pairs, 'plan.json'), '--plan-sha256', sha(readFileSync(join(pairs, 'plan.json')))];
  const worker = ['--worker-input', neural.args.inputPath, '--worker-input-sha256', neural.args.inputSha256,
    '--worker-output', neural.args.outputDirectory, '--worker-report-sha256', neural.args.reportSha256,
    '--reranker-worker-sha256', neural.args.workerSha256, '--model-manifest', neural.args.modelManifestPath, '--model-manifest-sha256', neural.args.modelManifestSha256];
  const supervision = ['--labels', labelPath, '--labels-sha256', sha(readFileSync(labelPath)), '--fit-options', optionPath,
    '--fit-options-sha256', sha(readFileSync(optionPath)), '--ablation', 'FULL'];
  const fitDir = join(root, 'fusion-fit'), fit = run(script, ['fit-rerank-fusion', ...common, ...plan, ...worker, ...supervision, '--output-dir', fitDir]);
  assert.equal(fit.status, 0, fit.stderr);
  const policyPath = join(fitDir, 'policy.json'), rankDir = join(root, 'fusion-rank');
  const ranked = run(script, ['rank-rerank-fusion', ...common, ...plan, ...worker, '--policy', policyPath,
    '--policy-sha256', sha(readFileSync(policyPath)), '--output-dir', rankDir]); assert.equal(ranked.status, 0, ranked.stderr);
  const output = readFileSync(join(rankDir, 'calibrated-results.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { ranked: string[] });
  assert.deepEqual(output.map(row => row.ranked), [['old'], ['new'], [], ['old'], ['new'], []]);
  const oof = readFileSync(join(fitDir, 'oof-diagnostics.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { status: string });
  assert.equal(oof.length, 3); assert.ok(oof.every(row => row.status === 'COMPLETE'));
  const stalePath = join(root, 'stale-plan.json');
  save(stalePath, { ...preparation.plan, binding: { ...preparation.plan.binding, consumerSha256: pin } });
  const stale = run(script, ['fit-rerank-fusion', ...common, '--plan', stalePath, '--plan-sha256', sha(readFileSync(stalePath)),
    ...worker, ...supervision, '--output-dir', join(root, 'stale-fit')]);
  assert.equal(stale.status, 1); assert.match(stale.stderr, /RERANK_PLAN_BINDING/);
  const missing = run(script, ['fit-rerank-fusion', ...common, ...plan, ...supervision, '--output-dir', join(root, 'missing-worker')]);
  assert.equal(missing.status, 1); assert.match(missing.stderr, /ARGUMENTS/);
  assert.deepEqual(readFileSync(join(original, 'prepared.json')), preparedBytes);
});
