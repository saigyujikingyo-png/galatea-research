import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { prepareRetrieval, rankRetrieval, retrievalEmbeddingInput } from '../scripts/memory-retrieval-eval.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery } from '../scripts/memory-retrieval-eval.ts';
import { loadQwenRetrievalVectorBank } from '../scripts/memory-qwen-vector-bank.ts';

// Synthetic receipts and vectors only. No Root run, pretrained model, labels, or GPU is opened.
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const pin = hash('synthetic model manifest'), worker = fileURLToPath(new URL('../scripts/memory-qwen-embedding-worker.py', import.meta.url));
const workerSha256 = hash(readFileSync(worker)), snapshot = '2026-12-29T00:00:00.000Z';
const memories: PublicMemory[] = Array.from({ length: 2033 }, (_, i) => ({ memoryId: 'm' + i, lang: 'zh',
  statement: `合成段落${i} café 日本語`, kind: 'fact', basis: 'observation', validFrom: null, validTo: null,
  sourceEventId: 'e' + i, createdAt: '2026-12-01T00:00:00.000Z', revoked: false }));
const queries: PublicQuery[] = Array.from({ length: 300 }, (_, i) => ({ queryId: 'q' + i, lang: 'en',
  text: `synthetic question ${i}`, asOf: '2026-12-10' }));
const full = prepareRetrieval(memories, queries, 'full', snapshot, { memoriesSha256: pin, queriesSha256: pin });
const native: PreparedRetrieval = { ...full, pool: 'native4', queries: queries.slice(0, 298).map((row, i) =>
  ({ ...row, grant: i === 0 ? [] : ['m0'] })) };
const axis = () => [1, ...new Array<number>(383).fill(0)];
type RecordValue = Record<string, unknown>;
const record = (value: unknown) => value as RecordValue;
const array = (value: unknown) => value as RecordValue[];
type Data = { input: { rowid: string; text: string; kind: 'query' | 'passage' }[];
  output: { rowid: string; embedding: number[] }[] };
type Meta = { report: RecordValue; index: RecordValue; launcherIndex: RecordValue; result: RecordValue };
function fixture(options: { data?: (data: Data) => void; meta?: (meta: Meta) => void; manifest?: (manifest: RecordValue) => void;
  manifestBytes?: (bytes: Buffer) => Buffer } = {}) {
  const temp = process.env.TMPDIR; assert.ok(temp, 'launcher must create INDEX before binding external TEMP/TMP/TMPDIR');
  assert.equal(process.env.TEMP, temp); assert.equal(process.env.TMP, temp);
  const directory = mkdtempSync(join(temp, 'qwen-bank-')), runDirectory = join(directory, 'worker');
  const save = (name: string, value: unknown) => writeFileSync(name, JSON.stringify(value) + '\n', { flag: 'wx' });
  save(join(directory, 'fixture-INDEX.json'), { scope: 'SYNTHETIC_RECEIPTS_NOT_GPU_EVIDENCE' }); mkdirSync(runDirectory);
  const input = retrievalEmbeddingInput(full).map(row => ({ rowid: row.id, text: row.text, kind: row.kind }));
  const data = { input, output: input.map(row => ({ rowid: row.rowid, embedding: axis() })) }; options.data?.(data);
  const inputPath = join(directory, 'input.jsonl'), outputPath = join(runDirectory, 'embeddings.jsonl');
  const inputBytes = Buffer.from(data.input.map(row => JSON.stringify(row)).join('\n') + '\n');
  const outputBytes = Buffer.from(data.output.map(row => JSON.stringify(row)).join('\n') + '\n');
  writeFileSync(inputPath, inputBytes, { flag: 'wx' }); writeFileSync(outputPath, outputBytes, { flag: 'wx' });
  const assets = [
    { path: 'config.json', bytes: 727, sha256: 'b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9' },
    { path: 'config_sentence_transformers.json', bytes: 215, sha256: '10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961' },
    { path: 'model.safetensors', bytes: 1191586416, sha256: '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd' },
    { path: 'tokenizer.json', bytes: 11423705, sha256: 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a' },
    { path: 'tokenizer_config.json', bytes: 9706, sha256: '253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0' },
  ];
  const tokenization = data.input.map((row, i) => ({ rowid: row.rowid, kind: row.kind, originalTokens: i === 0 ? 513 : 3,
    inputTokens: i === 0 ? 512 : 3, removedTokens: i === 0 ? 1 : 0, truncated: i === 0 }));
  const report: RecordValue = { format: 'memory-qwen-report-v1', status: 'complete', model: {
    modelId: 'Qwen/Qwen3-Embedding-0.6B', revision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', manifestSha256: pin,
    revisionBinding: 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES', files: assets },
    assetObservation: { expectedModelId: 'Qwen/Qwen3-Embedding-0.6B', expectedRevision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
      files: assets.map(row => ({ ...row, status: 'OBSERVED' })), manifestHashMatches: true, manifestSha256Expected: pin,
      manifestSha256Observed: pin, status: 'VERIFIED' }, workerSha256,
    input: { sha256: hash(inputBytes), bytes: inputBytes.length, rows: data.input.length, passageRows: 2033, queryRows: 300,
      rowOrderSha256: hash(JSON.stringify(data.input.map(row => row.rowid))) },
    output: { path: 'embeddings.jsonl', bytes: outputBytes.length, sha256: hash(outputBytes), shape: [2333, 384], dtype: 'float32' },
    policy: { allocatorCapScope: 'PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY', allocatorLimitBytes: 3221225472,
      attention: 'eager', automaticRetry: false, batchSize: 8, deadlineScope: 'COOPERATIVE_ROOT_ENFORCES_WALL_TIMEOUT',
      deadlineSeconds: 600, device: 'cuda:0', expectedPassageRows: 2033, expectedQueryRows: 300, inferenceDtype: 'float16',
      maxForwardBatches: 292, maxInputRows: 2333, maxLength: 512, network: 'LOCAL_FILES_ONLY_OFFLINE',
      normalization: 'FLOAT32_L2_AFTER_PROJECTION', paddingSide: 'left', passagePrefix: 'NONE', pooling: 'LAST_ATTENTION_MASK_ONE',
      probeForward: false, projection: 'FIRST_384_OF_1024', queryPromptSha256: '9fab7feb99edb69f560d85cf1bb849dd556c37f383d0336574f78f1303e90740',
      specialTokens: 'PINNED_FAST_TOKENIZER_ADD_SPECIAL_TOKENS_TRUE', training: false, truncationSide: 'right', useCache: false },
    actual: { batchShapes: Array.from({ length: 292 }, (_, i) => { const n = i === 291 ? 5 : 8, width = i === 0 ? 512 : 3;
      return { input: [n, width], hidden: [n, width, 1024], output: [n, 384] }; }),
      cpuPeakAllocation: 'NOT_MEASURED', cudaAllocatorLimitBytes: 3221225472, cudaPeakAllocatedBytes: 123456, cudaPeakReservedBytes: 234567,
      environment: { python: 'synthetic', system: 'synthetic', torch: 'synthetic', transformers: 'synthetic', tokenizers: 'synthetic',
        safetensors: 'synthetic', torchCuda: 'synthetic', torchThreads: 1, torchInteropThreads: 1 },
      forwardBatchesAttempted: 292, forwardBatchesCompleted: 292, gpuName: 'SYNTHETIC_NO_GPU', inferenceSeconds: 8, loadSeconds: 2,
      removedTokens: 1, rowsWritten: 2333, tokenization, tokenizedRows: 2333, truncatedRows: 1, unwrittenRows: 0 }, durationSeconds: 20 };
  const index: RecordValue = { format: 'memory-qwen-run-index-v1', state: 'COMPLETE', code: null, report: 'report.json',
    embeddings: 'embeddings.jsonl', scope: 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE' };
  const launcherIndex: RecordValue = { scope: 'ONE_FROZEN_QWEN384_DEV_BANK', sourceCommit: 'e'.repeat(40), rootHead: 'a'.repeat(40),
    hashes: { source: workerSha256, input: hash(inputBytes), oldInput: pin, manifest: pin }, rows: 2333, passages: 2033, queries: 300,
    conversion: 'id renamed rowid only; original order,text,kind unchanged', command: [process.execPath, '-I', '-B', worker,
      '--model-dir', join(directory, 'unused-model'), '--manifest', join(directory, 'unused-model-manifest.json'), '--manifest-sha256', pin,
      '--input', inputPath, '--output-dir', runDirectory, '--device', 'cuda:0', '--batch-size', '8'],
    hardTimeoutSeconds: 600, allocatorCapBytes: 3221225472, automaticReplay: false, formalSealed: 'NOT_RUN', createdAt: snapshot };
  const result: RecordValue = { exit: 0, timedOut: false, seconds: 22, workerUnchanged: true, inputUnchanged: true, manifestUnchanged: true,
    stdoutSha256: pin, stderrSha256: pin, automaticReplay: false, workerReportSha256: '' };
  options.meta?.({ report, index, launcherIndex, result });
  const reportPath = join(runDirectory, 'report.json'), indexPath = join(runDirectory, 'INDEX.json');
  const launcherIndexPath = join(directory, 'INDEX.json'), launcherResultPath = join(directory, 'RESULT.json');
  save(reportPath, report); save(indexPath, index); save(launcherIndexPath, launcherIndex);
  if (result.workerReportSha256 === '') result.workerReportSha256 = hash(readFileSync(reportPath)); save(launcherResultPath, result);
  const manifest: RecordValue = { format: 'memory-retrieval-qwen-bank-v1', inputPath, inputSha256: hash(inputBytes), runDirectory,
    indexSha256: hash(readFileSync(indexPath)), reportSha256: hash(readFileSync(reportPath)), modelManifestSha256: pin, workerSha256,
    exitCode: 0, launcherIndexPath, launcherIndexSha256: hash(readFileSync(launcherIndexPath)),
    launcherResultPath, launcherResultSha256: hash(readFileSync(launcherResultPath)) };
  options.manifest?.(manifest);
  let manifestBytes: Buffer = Buffer.from(JSON.stringify(manifest) + '\n'); manifestBytes = options.manifestBytes?.(manifestBytes) ?? manifestBytes;
  const manifestPath = join(directory, 'bank.json'); writeFileSync(manifestPath, manifestBytes, { flag: 'wx' });
  return { manifestPath, sha256: hash(manifestBytes), directory, report };
}
function load(item: ReturnType<typeof fixture>, prepared = full) { return loadQwenRetrievalVectorBank(prepared, item.manifestPath, item.sha256); }

test('full2333 bank serves native298 including empty grants, keeps truncated rows, and has no E5 identity', () => {
  const item = fixture(), before = JSON.stringify(native), bank = load(item), restricted = load(item, native);
  assert.equal(bank.vectors.size, 2333); assert.equal(restricted.vectors.size, 2333);
  assert.deepEqual(Object.keys(bank).sort(), ['modelManifestSha256', 'vectors', 'workerSha256']);
  assert.equal(bank.workerSha256, workerSha256); assert.deepEqual(bank.vectors.get('m:m0'), axis());
  assert.ok(Object.isFrozen(bank.vectors.get('m:m0'))); assert.equal(JSON.stringify(native), before);
  const empty = rankRetrieval({ ...native, queries: [native.queries[0]!] }, restricted, 'dense');
  assert.deepEqual(empty.results, [{ queryId: 'q0', ranked: [], abstain: true }]);
  assert.equal(empty.diagnostics[0]!.candidateCount, 0);
});

test('same-bank rules reject different live corpora and all-revoked inputs without re-preparing or fabricating rows', () => {
  const item = fixture();
  assert.throws(() => load(item, { ...full, queries: full.queries.slice(0, 299) }), /EXTRA_ROW/u);
  assert.throws(() => load(item, { ...native, memories: native.memories.slice(1), sourceMemoryCount: 2032,
    queries: native.queries.map(row => ({ ...row, grant: [] })) }), /EXTRA_ROW/u);
  const revoked: PreparedRetrieval = { ...native, memories: [], revokedIds: memories.map(row => row.memoryId),
    queries: native.queries.map(row => ({ ...row, grant: [] })) };
  assert.throws(() => load(item, revoked), /MEMORY_QWEN_BANK_EXTRA_ROW/u);
  assert.throws(() => load(item, { ...native, queries: [{ ...native.queries[0]!, queryId: 'absent' }] }), /MISSING_ROW/u);
  assert.throws(() => load(item, { ...native, queries: [{ ...native.queries[0]!, grant: ['unknown'] }] }), /PREPARED/u);
  assert.throws(() => load(item, { ...full, sourceMemoryCount: 2034 }), /PREPARED/u);
});

test('all manifest and receipt hashes, completed states, worker source and UTF8 are mandatory', () => {
  const item = fixture(); assert.throws(() => loadQwenRetrievalVectorBank(full, item.manifestPath, hash('wrong')), /FILE_HASH/u);
  const cases: [Parameters<typeof fixture>[0], RegExp][] = [
    [{ manifest: row => { row.format = 'memory-retrieval-e5-bank-v1'; } }, /BANK_MANIFEST/u],
    [{ manifest: row => { row.workerSha256 = pin; } }, /WORKER_SOURCE/u],
    [{ manifest: row => { row.launcherResultSha256 = pin; } }, /FILE_HASH/u],
    [{ manifest: row => { row.launcherIndexSha256 = pin; } }, /FILE_HASH/u],
    [{ meta: ({ index }) => { index.state = 'FAILED'; } }, /WORKER_INDEX/u],
    [{ meta: ({ report }) => { report.status = 'failed'; } }, /WORKER_REPORT/u],
    [{ manifest: row => { row.gold = {}; } }, /FIELDS/u],
    [{ manifestBytes: bytes => Buffer.concat([bytes, Buffer.from([255])]) }, /UTF8/u],
  ];
  for (const [options, expected] of cases) assert.throws(() => load(fixture(options)), expected);
});

test('frozen Qwen model, every official asset hash, projection and numerical policy cannot be substituted', () => {
  const changes: ((meta: Meta) => void)[] = [
    ({ report }) => { record(report.model).modelId = 'intfloat/multilingual-e5-small'; },
    ({ report }) => { record(report.model).revision = 'a'.repeat(40); },
    ({ report }) => { array(record(report.model).files)[2]!.sha256 = pin; },
    ({ report }) => { array(record(report.model).files)[0]!.bytes = 1; },
    ({ report }) => { array(record(report.assetObservation).files)[1]!.sha256 = pin; },
    ({ report }) => { record(report.assetObservation).status = 'INCOMPLETE'; },
    ({ report }) => { record(report.policy).projection = 'FIRST_384_AFTER_L2'; },
    ({ report }) => { record(report.policy).inferenceDtype = 'float32'; },
    ({ report }) => { record(report.policy).queryPromptSha256 = pin; },
  ];
  for (const meta of changes) assert.throws(() => load(fixture({ meta })), /WORKER_REPORT|MODEL_FILES|ASSET_OBSERVATION|QWEN_RECIPE/u);
});

test('292 forwards,2333 token rows, exact truncation accounting and every padded batch shape are checked', () => {
  const changes: ((meta: Meta) => void)[] = [
    ({ report }) => { record(report.actual).forwardBatchesAttempted = 293; },
    ({ report }) => { record(report.actual).forwardBatchesCompleted = 291; },
    ({ report }) => { record(report.actual).unwrittenRows = 1; },
    ({ report }) => { array(record(report.actual).tokenization).pop(); },
    ({ report }) => { array(record(report.actual).tokenization)[0]!.removedTokens = 0; },
    ({ report }) => { record(report.actual).truncatedRows = 0; },
    ({ report }) => { array(record(report.actual).tokenization)[0]!.rowid = 'q:q0'; },
    ({ report }) => { array(record(report.actual).batchShapes)[291]!.output = [8, 384]; },
    ({ report }) => { record(report.actual).cudaPeakReservedBytes = 3221225473; },
  ];
  for (const meta of changes) assert.throws(() => load(fixture({ meta })), /COUNTS|TOKEN_|BATCH_|INTEGER/u);
});

test('Root hard600s result and dispatch hashes are required alongside worker success', () => {
  const changes: ((meta: Meta) => void)[] = [
    ({ result }) => { result.exit = 1; }, ({ result }) => { result.timedOut = true; },
    ({ result }) => { result.seconds = 600; }, ({ result }) => { result.seconds = 19; },
    ({ result }) => { result.inputUnchanged = false; }, ({ result }) => { result.automaticReplay = true; },
    ({ result }) => { result.workerReportSha256 = pin; },
    ({ launcherIndex }) => { launcherIndex.hardTimeoutSeconds = 601; },
    ({ launcherIndex }) => { record(launcherIndex.hashes).input = pin; },
    ({ launcherIndex }) => { (launcherIndex.command as string[])[15] = 'cuda:1'; },
  ];
  for (const meta of changes) assert.throws(() => load(fixture({ meta })), /LAUNCHER_|DURATION/u);
});

test('raw text, input/output order and finite float32 unit384 vectors remain bound after rehashing receipts', () => {
  const cases: [Parameters<typeof fixture>[0], RegExp][] = [
    [{ data: data => { data.input[0]!.text += ' changed'; } }, /TEXT_BINDING/u],
    [{ data: data => { [data.input[0], data.input[1]] = [data.input[1]!, data.input[0]!]; } }, /INPUT_ORDER/u],
    [{ data: data => { data.output.reverse(); } }, /OUTPUT_ORDER/u],
    [{ data: data => { data.output[0]!.embedding = new Array<number>(384).fill(0); } }, /VECTOR_NORM/u],
    [{ data: data => { data.output[0]!.embedding[1] = 0.1; } }, /FLOAT32/u],
    [{ data: data => { data.output[0]!.embedding.pop(); } }, /FLOAT32/u],
    [{ data: data => { data.output[0]!.embedding[1] = Infinity; } }, /FLOAT32/u],
    [{ data: data => { data.input.pop(); } }, /JSONL_ROWS/u],
    [{ meta: ({ report }) => { record(report.input).rowOrderSha256 = pin; } }, /INPUT_REPORT/u],
    [{ meta: ({ report }) => { record(report.output).sha256 = pin; } }, /FILE_HASH/u],
  ];
  for (const [options, expected] of cases) assert.throws(() => load(fixture(options)), expected);
});

test('explicit CPU receipts preserve unmeasured allocation without inventing GPU evidence', () => {
  const item = fixture({ meta: ({ report, launcherIndex }) => {
    record(report.policy).device = 'cpu'; (launcherIndex.command as string[])[15] = 'cpu';
    const actual = record(report.actual); delete actual.gpuName;
    actual.cudaAllocatorLimitBytes = null; actual.cudaPeakAllocatedBytes = null; actual.cudaPeakReservedBytes = null;
    record(actual.environment).torchCuda = null;
  } });
  assert.equal(load(item).vectors.size, 2333);
});

test('review delta: a short row cannot lose tokens even when all sums and hashes are repaired', () => {
  const item = fixture({ meta: ({ report }) => {
    const actual = record(report.actual), row = array(actual.tokenization)[1]!;
    row.inputTokens = 2; row.removedTokens = 1; row.truncated = true;
    actual.removedTokens = 2; actual.truncatedRows = 2;
  } });
  assert.throws(() => load(item), /TOKEN_BINDING/u);
});

test('review delta: matching dispatch and policy cannot admit a noncanonical worker device', () => {
  for (const device of ['cuda:00', 'cuda:01', 'cuda:100', 'cuda:0\n']) {
    const item = fixture({ meta: ({ report, launcherIndex }) => {
      record(report.policy).device = device; (launcherIndex.command as string[])[15] = device;
    } });
    assert.throws(() => load(item), /DEVICE/u);
  }
});
