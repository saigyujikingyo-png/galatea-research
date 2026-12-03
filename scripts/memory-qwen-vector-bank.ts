/** Offline Qwen384 receipt consumer. No inference, ranking, grants, or E5 policy identity. */
import { createHash } from 'node:crypto';
import { lstatSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { retrievalEmbeddingInput } from './memory-retrieval-eval.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery, RetrievalVectorBank } from './memory-retrieval-eval.ts';

const MODEL = 'Qwen/Qwen3-Embedding-0.6B', REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3';
const WORKER_SHA256 = '355077ceb175028f7d8d239d899d890d6f633cc400b3c5a71df92d6c3d2aad7a';
const ROWS = 2333, PASSAGES = 2033, QUERIES = 300, BATCHES = 292, CAP = 3 * 1024 ** 3;
const ASSETS: Readonly<Record<string, readonly [number, string]>> = {
  'config.json': [727, 'b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9'],
  'config_sentence_transformers.json': [215, '10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961'],
  'model.safetensors': [1191586416, '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'],
  'tokenizer.json': [11423705, 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a'],
  'tokenizer_config.json': [9706, '253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0'],
};
const RECIPE = {
  batchSize: 8, maxLength: 512, inferenceDtype: 'float16', pooling: 'LAST_ATTENTION_MASK_ONE',
  projection: 'FIRST_384_OF_1024', normalization: 'FLOAT32_L2_AFTER_PROJECTION',
  queryPromptSha256: '9fab7feb99edb69f560d85cf1bb849dd556c37f383d0336574f78f1303e90740',
  passagePrefix: 'NONE', paddingSide: 'left', truncationSide: 'right',
  specialTokens: 'PINNED_FAST_TOKENIZER_ADD_SPECIAL_TOKENS_TRUE', attention: 'eager', useCache: false,
  training: false, network: 'LOCAL_FILES_ONLY_OFFLINE', maxInputRows: ROWS, expectedPassageRows: PASSAGES,
  expectedQueryRows: QUERIES, maxForwardBatches: BATCHES, allocatorLimitBytes: CAP,
  allocatorCapScope: 'PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY', deadlineSeconds: 600,
  deadlineScope: 'COOPERATIVE_ROOT_ENFORCES_WALL_TIMEOUT', automaticRetry: false, probeForward: false,
} as const;
const digest = (value: string | Uint8Array): string => createHash('sha256').update(value).digest('hex');
function check(value: unknown, code: string): asserts value { if (!value) throw new Error('MEMORY_QWEN_BANK_' + code); }
function object(value: unknown, keys: readonly string[]): Record<string, unknown> {
  check(value !== null && typeof value === 'object' && !Array.isArray(value), 'FIELDS');
  check(Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key)), 'FIELDS');
  return value as Record<string, unknown>;
}
function list(value: unknown, maximum: number): readonly unknown[] {
  check(Array.isArray(value) && value.length <= maximum, 'ROWS'); return value;
}
function text(value: unknown, maximum: number): string {
  check(typeof value === 'string' && value.trim().length > 0 && value.length <= maximum && !value.includes('\0')
    && Buffer.from(value, 'utf8').toString('utf8') === value, 'TEXT'); return value;
}
function hash(value: unknown): string { check(typeof value === 'string' && /^[a-f0-9]{64}$/u.test(value), 'HASH'); return value; }
function integer(value: unknown, maximum = Number.MAX_SAFE_INTEGER): number {
  check(Number.isSafeInteger(value) && (value as number) >= 0 && (value as number) <= maximum, 'INTEGER'); return value as number;
}
function duration(value: unknown): number {
  check(typeof value === 'number' && Number.isFinite(value) && value >= 0 && value < 600, 'DURATION'); return value;
}
function id(value: unknown, maximum = 120): string {
  const result = text(value, maximum); check(/^[A-Za-z0-9][A-Za-z0-9._:-]*$/u.test(result), 'ID'); return result;
}
function day(value: unknown): string {
  const result = text(value, 10), time = Date.parse(result + 'T00:00:00.000Z');
  check(/^\d{4}-\d{2}-\d{2}$/u.test(result) && Number.isFinite(time)
    && new Date(time).toISOString().slice(0, 10) === result, 'DATE'); return result;
}
function instant(value: unknown): number {
  const result = text(value, 40), time = Date.parse(result);
  check(/^\d{4}-\d{2}-\d{2}T.+(?:Z|[+-]\d{2}:\d{2})$/u.test(result) && Number.isSafeInteger(time) && time >= 0, 'DATE'); return time;
}
// The original checkedPrepared is private. Keep its boundary here; never re-prepare an already filtered live list.
function checkedPrepared(value: PreparedRetrieval): PreparedRetrieval {
  const row = object(value, ['format', 'pool', 'snapshotAsOfMs', 'inputs', 'sourceMemoryCount', 'revokedIds', 'memories', 'queries']);
  check(row.format === 'memory-retrieval-prepared-v1' && (row.pool === 'full' || row.pool === 'native4'), 'PREPARED');
  const snapshotAsOfMs = integer(row.snapshotAsOfMs), sourceMemoryCount = integer(row.sourceMemoryCount);
  const pins = object(row.inputs, ['memoriesSha256', 'queriesSha256']); hash(pins.memoriesSha256); hash(pins.queriesSha256);
  const memories = list(row.memories, 10_000).map(raw => {
    const item = object(raw, ['memoryId', 'lang', 'statement', 'kind', 'basis', 'validFrom', 'validTo', 'sourceEventId', 'createdAt', 'revoked']);
    id(item.memoryId); id(item.sourceEventId); text(item.statement, 4096);
    const from = item.validFrom === null ? null : day(item.validFrom), to = item.validTo === null ? null : day(item.validTo);
    check(['zh', 'en', 'ja'].includes(item.lang as string) && ['episode', 'fact', 'preference', 'plan', 'inference', 'self'].includes(item.kind as string)
      && ['self_report', 'observation', 'inference'].includes(item.basis as string) && item.revoked === false
      && instant(item.createdAt) <= snapshotAsOfMs && (from === null || to === null || from <= to), 'PREPARED');
    return item as unknown as PublicMemory;
  });
  const revokedIds = list(row.revokedIds, 10_000).map(value => id(value));
  const ids = new Set([...memories.map(item => item.memoryId), ...revokedIds]);
  const queries = list(row.queries, 2000).map(raw => {
    const item = object(raw, row.pool === 'full' ? ['queryId', 'lang', 'text', 'asOf'] : ['queryId', 'lang', 'text', 'asOf', 'grant']);
    id(item.queryId); text(item.text, 256); day(item.asOf); check(['zh', 'en', 'ja'].includes(item.lang as string), 'PREPARED');
    if (row.pool === 'native4') {
      const grant = list(item.grant, 4).map(value => id(value));
      check(new Set(grant).size === grant.length && grant.every(ref => ids.has(ref)), 'PREPARED');
    }
    return item as unknown as PublicQuery;
  });
  check(queries.length > 0 && memories.length + queries.length <= 4096 && memories.length + revokedIds.length === sourceMemoryCount
    && ids.size === sourceMemoryCount && new Set(queries.map(item => item.queryId)).size === queries.length, 'PREPARED');
  return value;
}
function canonical(path: string): string { return process.platform === 'win32' ? resolve(path).toLowerCase() : resolve(path); }
function existingPath(value: string, runtime = true, directory = false): string {
  check(isAbsolute(value), 'ABSOLUTE_PATH'); const path = resolve(value);
  check(canonical(realpathSync(path)) === canonical(path), 'LINK_PATH');
  for (let part = path; ; part = dirname(part)) { check(!lstatSync(part).isSymbolicLink(), 'LINK_PATH'); if (dirname(part) === part) break; }
  check(directory ? statSync(path).isDirectory() : statSync(path).isFile(), 'PATH_KIND');
  if (runtime) {
    const rel = relative(dirname(dirname(fileURLToPath(import.meta.url))), path);
    check(rel !== '' && (rel.startsWith('..' + sep) || isAbsolute(rel)), 'SOURCE_RUNTIME_PATH');
    check(!path.split(/[\\/]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ONEDRIVE_RUNTIME_PATH');
    check(process.platform !== 'win32' || /^D:[\\/]/iu.test(path), 'RUNTIME_DRIVE');
  }
  return path;
}
function bytes(path: string, maximum: number, runtime = true): Buffer {
  const actual = existingPath(path, runtime); check(statSync(actual).size <= maximum, 'FILE_SIZE');
  const result = readFileSync(actual); check(result.length <= maximum, 'FILE_SIZE'); return result;
}
function pinned(path: string, pin: unknown, maximum = 16 * 1024 * 1024): Buffer {
  const result = bytes(path, maximum); check(digest(result) === hash(pin), 'FILE_HASH'); return result;
}
function parse(data: Buffer): unknown {
  const value = data.toString('utf8'); check(Buffer.from(value, 'utf8').equals(data), 'UTF8');
  try { return JSON.parse(value) as unknown; } catch { throw new Error('MEMORY_QWEN_BANK_JSON'); }
}
function jsonl(data: Buffer): readonly unknown[] {
  const value = data.toString('utf8'); check(Buffer.from(value, 'utf8').equals(data), 'UTF8');
  const lines = value.split('\n'); if (lines.at(-1) === '') lines.pop();
  check(lines.length === ROWS && lines.every(line => line.trim().length > 0), 'JSONL_ROWS');
  return lines.map(line => parse(Buffer.from(line, 'utf8')));
}
function assets(value: unknown, observed = false): void {
  const entries = list(value, 5), seen = new Set<string>(); check(entries.length === 5, 'MODEL_FILES');
  for (const raw of entries) {
    const item = object(raw, observed ? ['path', 'bytes', 'sha256', 'status'] : ['path', 'bytes', 'sha256']);
    const name = text(item.path, 128), expected = ASSETS[name];
    check(expected && !seen.has(name) && item.bytes === expected[0] && item.sha256 === expected[1]
      && (!observed || item.status === 'OBSERVED'), 'MODEL_FILES'); seen.add(name);
  }
}

type InputRow = Readonly<{ rowid: string; text: string; kind: 'query' | 'passage' }>;
function accounting(value: unknown, rows: readonly InputRow[], device: string, seconds: number): void {
  const gpu = device.startsWith('cuda:');
  const actual = object(value, ['batchShapes', 'cpuPeakAllocation', 'cudaAllocatorLimitBytes', 'cudaPeakAllocatedBytes',
    'cudaPeakReservedBytes', 'environment', 'forwardBatchesAttempted', 'forwardBatchesCompleted', 'inferenceSeconds',
    'loadSeconds', 'removedTokens', 'rowsWritten', 'tokenization', 'tokenizedRows', 'truncatedRows', 'unwrittenRows',
    ...(gpu ? ['gpuName'] : [])]);
  check(actual.rowsWritten === ROWS && actual.tokenizedRows === ROWS && actual.unwrittenRows === 0
    && actual.forwardBatchesAttempted === BATCHES && actual.forwardBatchesCompleted === BATCHES, 'COUNTS');
  check(duration(actual.loadSeconds) + duration(actual.inferenceSeconds) <= seconds, 'TIMING');
  check(actual.cpuPeakAllocation === 'NOT_MEASURED' && actual.cudaAllocatorLimitBytes === (gpu ? CAP : null), 'ALLOCATION');
  if (gpu) {
    text(actual.gpuName, 512);
    check(integer(actual.cudaPeakAllocatedBytes, CAP) > 0
      && integer(actual.cudaPeakReservedBytes, CAP) >= (actual.cudaPeakAllocatedBytes as number), 'ALLOCATION');
  } else check(actual.cudaPeakAllocatedBytes === null && actual.cudaPeakReservedBytes === null, 'ALLOCATION');
  const environment = object(actual.environment, ['python', 'system', 'torch', 'transformers', 'tokenizers', 'safetensors',
    'torchCuda', 'torchThreads', 'torchInteropThreads']);
  for (const key of ['python', 'system', 'torch', 'transformers', 'tokenizers', 'safetensors']) text(environment[key], 128);
  check(environment.torchThreads === 1 && environment.torchInteropThreads === 1, 'THREADS');
  if (gpu || environment.torchCuda !== null) text(environment.torchCuda, 128);
  const tokens = list(actual.tokenization, ROWS); check(tokens.length === ROWS, 'TOKEN_COVERAGE');
  let removed = 0, truncated = 0;
  const lengths = tokens.map((raw, ordinal) => {
    const token = object(raw, ['rowid', 'kind', 'originalTokens', 'inputTokens', 'removedTokens', 'truncated']);
    const original = integer(token.originalTokens), used = integer(token.inputTokens, 512);
    check(token.rowid === rows[ordinal]!.rowid && token.kind === rows[ordinal]!.kind
      && used > 0 && used === Math.min(original, 512) && token.removedTokens === original - used
      && token.truncated === (original > used), 'TOKEN_BINDING');
    removed += original - used; truncated += Number(original > used); return used;
  });
  check(Number.isSafeInteger(removed) && actual.removedTokens === removed && actual.truncatedRows === truncated, 'TOKEN_TOTALS');
  const batches = list(actual.batchShapes, BATCHES); check(batches.length === BATCHES, 'BATCH_COVERAGE');
  batches.forEach((raw, ordinal) => {
    const batch = object(raw, ['input', 'hidden', 'output']), start = ordinal * 8;
    const count = Math.min(8, ROWS - start), width = Math.max(...lengths.slice(start, start + count));
    for (const [key, expected] of [['input', [count, width]], ['hidden', [count, width, 1024]], ['output', [count, 384]]] as const) {
      const actualShape = list(batch[key], expected.length);
      check(actualShape.length === expected.length && expected.every((part, i) => actualShape[i] === part), 'BATCH_SHAPE');
    }
  });
}
function launcher(manifest: Record<string, unknown>, device: string, workerSeconds: number): void {
  const result = object(parse(pinned(text(manifest.launcherResultPath, 2048), manifest.launcherResultSha256, 65536)),
    ['exit', 'timedOut', 'seconds', 'workerUnchanged', 'inputUnchanged', 'manifestUnchanged', 'stdoutSha256',
      'stderrSha256', 'automaticReplay', 'workerReportSha256']);
  check(result.exit === 0 && result.timedOut === false && result.workerUnchanged === true && result.inputUnchanged === true
    && result.manifestUnchanged === true && result.automaticReplay === false
    && result.workerReportSha256 === manifest.reportSha256 && duration(result.seconds) >= workerSeconds, 'LAUNCHER_RESULT');
  hash(result.stdoutSha256); hash(result.stderrSha256);
  const index = object(parse(pinned(text(manifest.launcherIndexPath, 2048), manifest.launcherIndexSha256, 65536)),
    ['scope', 'sourceCommit', 'rootHead', 'hashes', 'rows', 'passages', 'queries', 'conversion', 'command',
      'hardTimeoutSeconds', 'allocatorCapBytes', 'automaticReplay', 'formalSealed', 'createdAt']);
  check(index.scope === 'ONE_FROZEN_QWEN384_DEV_BANK' && index.rows === ROWS && index.passages === PASSAGES
    && index.queries === QUERIES && index.hardTimeoutSeconds === 600 && index.allocatorCapBytes === CAP
    && index.automaticReplay === false && index.formalSealed === 'NOT_RUN'
    && index.conversion === 'id renamed rowid only; original order,text,kind unchanged', 'LAUNCHER_INDEX');
  for (const key of ['sourceCommit', 'rootHead']) check(typeof index[key] === 'string' && /^[a-f0-9]{40}$/u.test(index[key]), 'COMMIT');
  instant(index.createdAt);
  const hashes = object(index.hashes, ['source', 'input', 'oldInput', 'manifest']); hash(hashes.oldInput);
  check(hashes.source === manifest.workerSha256 && hashes.input === manifest.inputSha256
    && hashes.manifest === manifest.modelManifestSha256, 'LAUNCHER_BINDING');
  const command = list(index.command, 18).map(value => text(value, 2048));
  check(command.length === 18 && command[1] === '-I' && command[2] === '-B'
    && isAbsolute(command[0]!) && isAbsolute(command[3]!) && basename(command[3]!) === 'memory-qwen-embedding-worker.py'
    && command[4] === '--model-dir' && isAbsolute(command[5]!) && command[6] === '--manifest' && isAbsolute(command[7]!)
    && command[8] === '--manifest-sha256' && command[9] === manifest.modelManifestSha256
    && command[10] === '--input' && isAbsolute(command[11]!) && canonical(command[11]!) === canonical(manifest.inputPath as string)
    && command[12] === '--output-dir' && isAbsolute(command[13]!) && canonical(command[13]!) === canonical(manifest.runDirectory as string)
    && command[14] === '--device' && command[15] === device && command[16] === '--batch-size' && command[17] === '8', 'LAUNCHER_COMMAND');
}

/** Pin only after the trusted launcher completes. Manifest fields are the original bank's nine fields
 * with format memory-retrieval-qwen-bank-v1, plus launcherIndexPath/launcherIndexSha256 and
 * launcherResultPath/launcherResultSha256. This checks receipt consistency, not device authenticity.
 * A full-300 bank serves native query subsets (including empty grants), never a different live corpus.
 * An all-revoked/zero-live prepared therefore cannot consume this fixed 2033-passage bank.
 * Qv3 must independently bind its policy to Qwen model/revision and this loader's source identity. */
export function loadQwenRetrievalVectorBank(preparedInput: PreparedRetrieval, manifestPath: string, manifestSha256: string): RetrievalVectorBank {
  const prepared = checkedPrepared(preparedInput);
  const manifest = object(parse(pinned(manifestPath, manifestSha256, 65536)), ['format', 'inputPath', 'inputSha256', 'runDirectory',
    'indexSha256', 'reportSha256', 'modelManifestSha256', 'workerSha256', 'exitCode',
    'launcherIndexPath', 'launcherIndexSha256', 'launcherResultPath', 'launcherResultSha256']);
  check(manifest.format === 'memory-retrieval-qwen-bank-v1' && manifest.exitCode === 0, 'BANK_MANIFEST');
  const runDirectory = existingPath(text(manifest.runDirectory, 2048), true, true);
  const modelManifestSha256 = hash(manifest.modelManifestSha256), workerSha256 = hash(manifest.workerSha256);
  check(workerSha256 === WORKER_SHA256 && digest(bytes(join(dirname(fileURLToPath(import.meta.url)), 'memory-qwen-embedding-worker.py'),
    1024 * 1024, false)) === WORKER_SHA256, 'WORKER_SOURCE');
  const index = object(parse(pinned(join(runDirectory, 'INDEX.json'), manifest.indexSha256, 65536)),
    ['format', 'state', 'code', 'report', 'embeddings', 'scope']);
  check(index.format === 'memory-qwen-run-index-v1' && index.state === 'COMPLETE' && index.code === null
    && index.report === 'report.json' && index.embeddings === 'embeddings.jsonl'
    && index.scope === 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE', 'WORKER_INDEX');
  const report = object(parse(pinned(join(runDirectory, 'report.json'), manifest.reportSha256)),
    ['format', 'status', 'model', 'assetObservation', 'workerSha256', 'input', 'output', 'policy', 'actual', 'durationSeconds']);
  const model = object(report.model, ['modelId', 'revision', 'manifestSha256', 'revisionBinding', 'files']);
  check(report.format === 'memory-qwen-report-v1' && report.status === 'complete' && report.workerSha256 === workerSha256
    && model.modelId === MODEL && model.revision === REVISION && model.manifestSha256 === modelManifestSha256
    && model.revisionBinding === 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES', 'WORKER_REPORT');
  assets(model.files);
  const observation = object(report.assetObservation, ['expectedModelId', 'expectedRevision', 'files', 'manifestHashMatches',
    'manifestSha256Expected', 'manifestSha256Observed', 'status']);
  check(observation.status === 'VERIFIED' && observation.expectedModelId === MODEL && observation.expectedRevision === REVISION
    && observation.manifestHashMatches === true && observation.manifestSha256Expected === modelManifestSha256
    && observation.manifestSha256Observed === modelManifestSha256, 'ASSET_OBSERVATION'); assets(observation.files, true);
  const policy = object(report.policy, ['device', ...Object.keys(RECIPE)]);
  for (const [key, value] of Object.entries(RECIPE)) check(policy[key] === value, 'QWEN_RECIPE');
  const device = text(policy.device, 128); check(device === 'cpu' || /^cuda:(?:0|[1-9][0-9]?)$/u.exec(device)?.[0] === device, 'DEVICE');
  const seconds = duration(report.durationSeconds); launcher(manifest, device, seconds);
  const inputBytes = pinned(text(manifest.inputPath, 2048), manifest.inputSha256);
  const rows: InputRow[] = jsonl(inputBytes).map(value => {
    const row = object(value, ['rowid', 'text', 'kind']), rowid = id(row.rowid, 128);
    check(row.kind === 'passage' || row.kind === 'query', 'INPUT');
    const original = text(row.text, 32768); check(Buffer.byteLength(original, 'utf8') <= 32768, 'INPUT');
    return { rowid, text: original, kind: row.kind };
  });
  const input = object(report.input, ['sha256', 'bytes', 'rows', 'queryRows', 'passageRows', 'rowOrderSha256']);
  check(input.sha256 === manifest.inputSha256 && input.bytes === inputBytes.length && input.rows === ROWS
    && input.queryRows === QUERIES && input.passageRows === PASSAGES && rows.filter(row => row.kind === 'query').length === QUERIES
    && new Set(rows.map(row => row.rowid)).size === ROWS
    && input.rowOrderSha256 === digest(JSON.stringify(rows.map(row => row.rowid))), 'INPUT_REPORT');
  const expectedRows = retrievalEmbeddingInput(prepared), expected = new Map(expectedRows.map(row => [row.id, row]));
  let consumed = 0;
  for (const row of rows) {
    const wanted = expected.get(row.rowid);
    if (wanted) {
      check(row.text === wanted.text && row.kind === wanted.kind, 'TEXT_BINDING');
      check(expectedRows[consumed]?.id === row.rowid, 'INPUT_ORDER'); consumed += 1;
    } else check(prepared.pool === 'native4' && row.kind === 'query' && row.rowid.startsWith('q:'), 'EXTRA_ROW');
  }
  check(consumed === expected.size, 'MISSING_ROW'); accounting(report.actual, rows, device, seconds);
  const output = object(report.output, ['path', 'bytes', 'sha256', 'shape', 'dtype']), shape = list(output.shape, 2);
  check(output.path === 'embeddings.jsonl' && output.dtype === 'float32' && shape.length === 2 && shape[0] === ROWS && shape[1] === 384, 'SHAPE');
  const outputBytes = pinned(join(runDirectory, 'embeddings.jsonl'), output.sha256, 128 * 1024 * 1024);
  check(output.bytes === outputBytes.length, 'OUTPUT_BYTES');
  const vectors = new Map<string, readonly number[]>();
  jsonl(outputBytes).forEach((value, ordinal) => {
    const row = object(value, ['rowid', 'embedding']); check(row.rowid === rows[ordinal]!.rowid, 'OUTPUT_ORDER');
    const values = list(row.embedding, 384);
    check(values.length === 384 && values.every(value => typeof value === 'number' && Number.isFinite(value)
      && Math.fround(value) === value), 'FLOAT32');
    const coordinates = values as readonly number[];
    check(Math.abs(Math.hypot(...coordinates) - 1) <= 1e-4, 'VECTOR_NORM');
    vectors.set(row.rowid as string, Object.freeze([...coordinates]));
  });
  return { modelManifestSha256, workerSha256, vectors };
}
