/** Offline MEM-RET consumer. No model execution, raw annotation projection, Store or grant creation. */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { buildMemoryHybridIndex, fitMemoryHybridPolicyAcrossPools, rankMemoryHybrid } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridFitOptions, MemoryHybridIndex, MemoryHybridMode, MemoryHybridPolicy,
  MemoryHybridPooledDevelopmentExample } from '../src/memory-hybrid-retrieval.ts';

const MODEL = 'intfloat/multilingual-e5-small', REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3';
const MEMORY_KEYS = ['memoryId', 'lang', 'statement', 'kind', 'basis', 'validFrom', 'validTo', 'sourceEventId', 'createdAt', 'revoked'];
const QUERY_KEYS = ['queryId', 'lang', 'text', 'asOf'];
const LANGUAGES = ['zh', 'en', 'ja'];
const OPTIONS = ['epochs', 'learningRate', 'l2', 'maxNegativesPerQuery', 'minimumAnswerableCoverage',
  'minimumNoAnswerRejection', 'maximumWrongTopRate'];
export type RetrievalPool = 'full' | 'native4';
export type PublicMemory = Readonly<{ memoryId: string; lang: 'zh' | 'en' | 'ja'; statement: string;
  kind: string; basis: string; validFrom: string | null; validTo: string | null; sourceEventId: string;
  createdAt: string; revoked: boolean }>;
export type PublicQuery = Readonly<{ queryId: string; lang: 'zh' | 'en' | 'ja'; text: string; asOf: string;
  grant?: readonly string[] }>;
export type PreparedRetrieval = Readonly<{ format: 'memory-retrieval-prepared-v1'; pool: RetrievalPool;
  snapshotAsOfMs: number; inputs: Readonly<{ memoriesSha256: string; queriesSha256: string }>;
  sourceMemoryCount: number; revokedIds: readonly string[]; memories: readonly PublicMemory[]; queries: readonly PublicQuery[] }>;
export type EmbeddingRow = Readonly<{ id: string; text: string; kind: 'query' | 'passage' }>;
export type RetrievalVectorBank = Readonly<{ modelManifestSha256: string; workerSha256: string;
  vectors: ReadonlyMap<string, readonly number[]> }>;
export type RetrievalLabelProjection = Readonly<{ format: 'memory-retrieval-label-projection-v1'; pool: RetrievalPool;
  queriesSha256: string; semanticFamilyMapSha256: string;
  examples: readonly Readonly<{ queryId: string; familyId: string; partition: 'fit' | 'calibration';
    relevantMemoryIds: readonly string[] }>[] }>;
export type RetrievalPolicy = Readonly<{ format: 'memory-retrieval-policy-v1'; pool: RetrievalPool;
  modelId: typeof MODEL; modelRevision: typeof REVISION; modelManifestSha256: string; workerSha256: string;
  fitInputs: PreparedRetrieval['inputs']; semanticFamilyMapSha256: string; policy: MemoryHybridPolicy }>;
export type RetrievalResult = Readonly<{ queryId: string; ranked: readonly string[]; abstain: boolean }>;

function check(value: unknown, code: string): asserts value { if (!value) throw new Error('MEMORY_EVAL_' + code); }
const digest = (bytes: string | Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function hash(value: unknown): string { check(typeof value === 'string' && /^[a-f0-9]{64}$/u.test(value), 'HASH'); return value; }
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
function id(value: unknown): string {
  const valueText = text(value, 120); check(/^[A-Za-z0-9][A-Za-z0-9._:-]*$/u.test(valueText), 'ID'); return valueText;
}
function day(value: unknown): string {
  const valueText = text(value, 10), milliseconds = Date.parse(valueText + 'T00:00:00.000Z');
  check(/^\d{4}-\d{2}-\d{2}$/u.test(valueText) && Number.isFinite(milliseconds)
    && new Date(milliseconds).toISOString().slice(0, 10) === valueText, 'DATE'); return valueText;
}
function instant(value: unknown): number {
  const valueText = text(value, 40), milliseconds = Date.parse(valueText);
  check(/^\d{4}-\d{2}-\d{2}T.+(?:Z|[+-]\d{2}:\d{2})$/u.test(valueText)
    && Number.isSafeInteger(milliseconds) && milliseconds >= 0, 'DATE'); return milliseconds;
}
function pool(value: unknown): RetrievalPool { check(value === 'full' || value === 'native4', 'POOL'); return value; }
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value); }
  return value;
}
function memory(raw: unknown): PublicMemory {
  const row = object(raw, MEMORY_KEYS);
  check(LANGUAGES.includes(row.lang as string) && ['episode', 'fact', 'preference', 'plan', 'inference', 'self'].includes(row.kind as string)
    && ['self_report', 'observation', 'inference'].includes(row.basis as string) && typeof row.revoked === 'boolean', 'MEMORY');
  const validFrom = row.validFrom === null ? null : day(row.validFrom), validTo = row.validTo === null ? null : day(row.validTo);
  check(validFrom === null || validTo === null || validFrom <= validTo, 'VALIDITY'); instant(row.createdAt);
  return { memoryId: id(row.memoryId), lang: row.lang as PublicMemory['lang'], statement: text(row.statement, 4096),
    kind: row.kind as string, basis: row.basis as string, validFrom, validTo, sourceEventId: id(row.sourceEventId),
    createdAt: row.createdAt as string, revoked: row.revoked };
}
function query(raw: unknown, kind: RetrievalPool): PublicQuery {
  const row = object(raw, kind === 'full' ? QUERY_KEYS : [...QUERY_KEYS, 'grant']);
  check(LANGUAGES.includes(row.lang as string), 'QUERY');
  const base = { queryId: id(row.queryId), lang: row.lang as PublicQuery['lang'], text: text(row.text, 256), asOf: day(row.asOf) };
  if (kind === 'full') return base;
  const grant = list(row.grant, 4).map(id); check(new Set(grant).size === grant.length, 'GRANT');
  return { ...base, grant };
}
export function prepareRetrieval(rawMemories: readonly unknown[], rawQueries: readonly unknown[], kind: RetrievalPool,
  snapshotAsOf: string, inputs: PreparedRetrieval['inputs']): PreparedRetrieval {
  pool(kind); const snapshotAsOfMs = instant(snapshotAsOf);
  hash(inputs.memoriesSha256); hash(inputs.queriesSha256);
  const memories = list(rawMemories, 10_000).map(memory), queries = list(rawQueries, 2000).map(value => query(value, kind));
  check(memories.length > 0 && queries.length > 0, 'EMPTY_INPUT');
  const ids = new Set(memories.map(row => row.memoryId));
  check(ids.size === memories.length && new Set(queries.map(row => row.queryId)).size === queries.length, 'DUPLICATE_ID');
  check(queries.every(row => row.grant === undefined || row.grant.every(value => ids.has(value))), 'GRANT_UNKNOWN');
  const live = memories.filter(row => !row.revoked);
  check(live.every(row => instant(row.createdAt) <= snapshotAsOfMs), 'SNAPSHOT_BEFORE_MEMORY');
  check(live.length + queries.length <= 4096, 'E5_ROW_LIMIT');
  return freeze({ format: 'memory-retrieval-prepared-v1', pool: kind, snapshotAsOfMs, inputs: { ...inputs },
    sourceMemoryCount: memories.length, revokedIds: memories.filter(row => row.revoked).map(row => row.memoryId), memories: live, queries });
}
export function retrievalEmbeddingInput(prepared: PreparedRetrieval): readonly EmbeddingRow[] {
  return [...prepared.memories.map(row => ({ id: 'm:' + row.memoryId, text: row.statement, kind: 'passage' as const })),
    ...prepared.queries.map(row => ({ id: 'q:' + row.queryId, text: row.text, kind: 'query' as const }))];
}

function checkedPrepared(raw: unknown): PreparedRetrieval {
  const row = object(raw, ['format', 'pool', 'snapshotAsOfMs', 'inputs', 'sourceMemoryCount', 'revokedIds', 'memories', 'queries']);
  check(row.format === 'memory-retrieval-prepared-v1' && Number.isSafeInteger(row.snapshotAsOfMs)
    && (row.snapshotAsOfMs as number) >= 0 && Number.isSafeInteger(row.sourceMemoryCount), 'PREPARED');
  const kind = pool(row.pool), inputs = object(row.inputs, ['memoriesSha256', 'queriesSha256']);
  const memories = list(row.memories, 10_000).map(memory), queries = list(row.queries, 2000).map(value => query(value, kind));
  const revokedIds = list(row.revokedIds, 10_000).map(id), ids = new Set([...memories.map(value => value.memoryId), ...revokedIds]);
  check(queries.length > 0 && memories.length + queries.length <= 4096 && memories.length + revokedIds.length === row.sourceMemoryCount
    && ids.size === row.sourceMemoryCount && new Set(queries.map(value => value.queryId)).size === queries.length
    && memories.every(value => !value.revoked && instant(value.createdAt) <= (row.snapshotAsOfMs as number))
    && queries.every(value => value.grant === undefined || value.grant.every(ref => ids.has(ref))), 'PREPARED');
  return freeze({ format: 'memory-retrieval-prepared-v1', pool: kind, snapshotAsOfMs: row.snapshotAsOfMs as number,
    inputs: { memoriesSha256: hash(inputs.memoriesSha256), queriesSha256: hash(inputs.queriesSha256) },
    sourceMemoryCount: row.sourceMemoryCount as number, revokedIds, memories, queries });
}
function vector(value: unknown): readonly number[] {
  const values = list(value, 384);
  check(values.length === 384 && values.every(coordinate => typeof coordinate === 'number' && Number.isFinite(coordinate)), 'VECTOR');
  const numbers = values as readonly number[];
  check(Math.abs(Math.sqrt(numbers.reduce((sum, coordinate) => sum + coordinate * coordinate, 0)) - 1) <= 1e-4, 'VECTOR_NORM');
  return Object.freeze([...numbers]);
}
function bankVector(bank: RetrievalVectorBank, identifier: string): readonly number[] {
  check(bank.vectors.has(identifier), 'VECTOR_MISSING'); return vector(bank.vectors.get(identifier));
}
function pools(prepared: PreparedRetrieval, bank: RetrievalVectorBank): ReadonlyMap<string, MemoryHybridIndex> {
  hash(bank.modelManifestSha256); hash(bank.workerSha256);
  const candidates = prepared.memories.map(row => ({ ref: { id: row.memoryId, revision: 1 }, text: row.statement,
    language: row.lang, embedding: bankVector(bank, 'm:' + row.memoryId),
    metadata: { recordedAtMs: instant(row.createdAt), importance: null, sourceReliability: null } }));
  // The full index is shared. Each native grant gets its own BM25 collection statistics.
  const full = prepared.pool === 'full' ? buildMemoryHybridIndex(candidates) : null;
  return new Map(prepared.queries.map(row => [row.queryId, full ?? buildMemoryHybridIndex(candidates.filter(candidate =>
    row.grant!.includes(candidate.ref.id)))]));
}
function numericQuery(prepared: PreparedRetrieval, bank: RetrievalVectorBank, row: PublicQuery) {
  // Historical question date is not the corpus read time. No validity/category hard filter.
  return { text: row.text, embedding: bankVector(bank, 'q:' + row.queryId), asOfMs: prepared.snapshotAsOfMs, limit: 10 };
}
export function fitRetrieval(preparedInput: PreparedRetrieval, bank: RetrievalVectorBank, rawLabels: unknown, rawOptions: unknown) {
  const prepared = checkedPrepared(preparedInput);
  check(rawLabels !== null && typeof rawLabels === 'object' && Object.hasOwn(rawLabels, 'semanticFamilyMapSha256'), 'FAMILY_MAP_REQUIRED');
  const labels = object(rawLabels, ['format', 'pool', 'queriesSha256', 'semanticFamilyMapSha256', 'examples']);
  check(labels.format === 'memory-retrieval-label-projection-v1' && labels.pool === prepared.pool
    && labels.queriesSha256 === prepared.inputs.queriesSha256, 'LABEL_BINDING');
  const semanticFamilyMapSha256 = hash(labels.semanticFamilyMapSha256);
  const optionsRow = object(rawOptions, OPTIONS);
  check(OPTIONS.every(key => typeof optionsRow[key] === 'number' && Number.isFinite(optionsRow[key])), 'FIT_OPTIONS');
  const options = optionsRow as unknown as MemoryHybridFitOptions;
  const indices = pools(prepared, bank), byQuery = new Map(prepared.queries.map(row => [row.queryId, row]));
  const seen = new Set<string>();
  const examples: MemoryHybridPooledDevelopmentExample[] = list(labels.examples, 2000).map(raw => {
    const row = object(raw, ['queryId', 'familyId', 'partition', 'relevantMemoryIds']), queryId = id(row.queryId);
    const sourceQuery = byQuery.get(queryId); check(sourceQuery !== undefined && !seen.has(queryId), 'LABEL_QUERY'); seen.add(queryId);
    check(row.partition === 'fit' || row.partition === 'calibration', 'PARTITION');
    const relevantMemoryIds = list(row.relevantMemoryIds, 100).map(id);
    check(new Set(relevantMemoryIds).size === relevantMemoryIds.length, 'LABEL_REFS');
    // The production fitter verifies every exact ref belongs to this query's index.
    return { index: indices.get(queryId)!, familyId: text(row.familyId, 128), partition: row.partition,
      query: numericQuery(prepared, bank, sourceQuery), relevantRefs: relevantMemoryIds.map(value => ({ id: value, revision: 1 })) };
  });
  check(seen.size === prepared.queries.length, 'LABEL_COVERAGE');
  const fitted = fitMemoryHybridPolicyAcrossPools(examples, options);
  const artifact: RetrievalPolicy = freeze({ format: 'memory-retrieval-policy-v1', pool: prepared.pool,
    modelId: MODEL, modelRevision: REVISION, modelManifestSha256: bank.modelManifestSha256, workerSha256: bank.workerSha256,
    fitInputs: prepared.inputs, semanticFamilyMapSha256, policy: fitted.policy });
  return { artifact, report: fitted.report, status: fitted.status };
}
function checkedPolicy(raw: unknown, prepared: PreparedRetrieval, bank: RetrievalVectorBank): MemoryHybridPolicy {
  const row = object(raw, ['format', 'pool', 'modelId', 'modelRevision', 'modelManifestSha256', 'workerSha256', 'fitInputs',
    'semanticFamilyMapSha256', 'policy']);
  check(row.format === 'memory-retrieval-policy-v1' && row.pool === prepared.pool && row.modelId === MODEL && row.modelRevision === REVISION
    && row.modelManifestSha256 === bank.modelManifestSha256 && row.workerSha256 === bank.workerSha256, 'POLICY_BINDING');
  const inputs = object(row.fitInputs, ['memoriesSha256', 'queriesSha256']);
  hash(inputs.memoriesSha256); hash(inputs.queriesSha256); hash(row.semanticFamilyMapSha256);
  // Training input hashes are provenance, not a requirement to reuse the training corpus at inference.
  const policy = object(row.policy, ['version', 'featureSchema', 'coefficients', 'centers', 'scales', 'calibration']);
  check(policy.version === 1, 'POLICY_VERSION');
  return policy as unknown as MemoryHybridPolicy; // All numerical policy fields are validated by rankMemoryHybrid.
}
export function rankRetrieval(preparedInput: PreparedRetrieval, bank: RetrievalVectorBank, mode: MemoryHybridMode, rawPolicy?: unknown) {
  const prepared = checkedPrepared(preparedInput), indices = pools(prepared, bank);
  check(['lexical', 'dense', 'hybrid'].includes(mode), 'MODE');
  check(mode !== 'hybrid' || rawPolicy !== undefined, 'POLICY_REQUIRED');
  const policy = rawPolicy === undefined ? undefined : checkedPolicy(rawPolicy, prepared, bank);
  const diagnostics = prepared.queries.map(row => {
    const result = rankMemoryHybrid(indices.get(row.queryId)!, numericQuery(prepared, bank, row),
      policy === undefined ? { mode } : { mode, policy });
    return { queryId: row.queryId, candidateCount: indices.get(row.queryId)!.size, ...result };
  });
  const results: RetrievalResult[] = diagnostics.map(row => ({ queryId: row.queryId,
    ranked: row.hits.map(hit => hit.ref.id), abstain: row.status === 'rejected' }));
  check(results.length === prepared.queries.length && results.every(row => row.ranked.every(ref => !prepared.revokedIds.includes(ref))), 'RESULTS');
  return { results, diagnostics, calibration: policy === undefined ? 'UNCALIBRATED_BASELINE' as const : policy.calibration[mode].status };
}

function canonical(path: string): string { return process.platform === 'win32' ? resolve(path).toLowerCase() : resolve(path); }
function existingPath(value: string, runtime: boolean, directory = false): string {
  check(isAbsolute(value), 'ABSOLUTE_PATH');
  const path = resolve(value), real = realpathSync(path);
  check(canonical(real) === canonical(path), 'LINK_PATH');
  check(directory ? statSync(path).isDirectory() : statSync(path).isFile(), 'PATH_KIND');
  if (runtime) {
    const source = dirname(dirname(fileURLToPath(import.meta.url))), rel = relative(source, path);
    check(rel !== '' && (rel.startsWith('..' + sep) || isAbsolute(rel)), 'SOURCE_RUNTIME_PATH');
    check(!path.split(/[\\/]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ONEDRIVE_RUNTIME_PATH');
    check(process.platform !== 'win32' || /^D:[\\/]/iu.test(path), 'RUNTIME_DRIVE');
  }
  return path;
}
function bytes(path: string, maximum: number, runtime = true): Buffer {
  const actual = existingPath(path, runtime); check(statSync(actual).size <= maximum, 'FILE_SIZE');
  const data = readFileSync(actual); check(data.length <= maximum, 'FILE_SIZE'); return data;
}
function parse(data: Buffer): unknown {
  const value = data.toString('utf8'); check(Buffer.from(value, 'utf8').equals(data), 'UTF8');
  try { return JSON.parse(value) as unknown; } catch { throw new Error('MEMORY_EVAL_JSON'); }
}
function jsonl(data: Buffer, maximum: number): readonly unknown[] {
  const value = data.toString('utf8'); check(Buffer.from(value, 'utf8').equals(data), 'UTF8');
  const lines = value.split('\n'); if (lines.at(-1) === '') lines.pop();
  check(lines.length > 0 && lines.length <= maximum && lines.every(line => line.trim().length > 0), 'JSONL_ROWS');
  return lines.map(line => parse(Buffer.from(line, 'utf8')));
}
function pinned(path: string, pin: string, maximum = 16 * 1024 * 1024): Buffer {
  const data = bytes(path, maximum); check(digest(data) === hash(pin), 'FILE_HASH'); return data;
}
function writeJson(path: string, value: unknown): void { writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx' }); }
function writeJsonl(path: string, rows: readonly unknown[]): void {
  writeFileSync(path, rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
}

/** The launcher pins this small manifest only after the original worker has exited 0.
 * This verifies the original receipt chain; it does not execute or authenticate a device. */
export function loadRetrievalVectorBank(preparedInput: PreparedRetrieval, manifestPath: string, manifestSha256: string): RetrievalVectorBank {
  const prepared = checkedPrepared(preparedInput);
  const manifest = object(parse(pinned(manifestPath, manifestSha256)), ['format', 'inputPath', 'inputSha256', 'runDirectory',
    'indexSha256', 'reportSha256', 'modelManifestSha256', 'workerSha256', 'exitCode']);
  check(manifest.format === 'memory-retrieval-e5-bank-v1' && manifest.exitCode === 0, 'BANK_MANIFEST');
  const runDirectory = existingPath(text(manifest.runDirectory, 2048), true, true);
  const index = object(parse(pinned(join(runDirectory, 'INDEX.json'), hash(manifest.indexSha256))),
    ['format', 'state', 'code', 'report', 'embeddings', 'scope']);
  check(index.format === 'memory-e5-run-index-v1' && index.state === 'COMPLETE' && index.code === null
    && index.report === 'report.json' && index.embeddings === 'embeddings.jsonl'
    && index.scope === 'FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE', 'WORKER_INDEX');
  const report = object(parse(pinned(join(runDirectory, 'report.json'), hash(manifest.reportSha256))),
    ['format', 'status', 'model', 'workerSha256', 'input', 'output', 'policy', 'actual', 'durationSeconds']);
  const model = object(report.model, ['modelId', 'revision', 'manifestSha256', 'revisionBinding', 'files']);
  const modelManifestSha256 = hash(manifest.modelManifestSha256), workerSha256 = hash(manifest.workerSha256);
  check(report.format === 'memory-e5-report-v1' && report.status === 'complete' && report.workerSha256 === workerSha256
    && model.modelId === MODEL && model.revision === REVISION && model.manifestSha256 === modelManifestSha256
    && model.revisionBinding === 'LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES', 'WORKER_REPORT');
  check(workerSha256 === digest(bytes(join(dirname(fileURLToPath(import.meta.url)), 'memory-embedding-worker.py'), 1024 * 1024, false)), 'WORKER_SOURCE');
  const names = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors'];
  const artifacts = list(model.files, 5).map(value => {
    const entry = object(value, ['path', 'bytes', 'sha256']); hash(entry.sha256);
    check(names.includes(entry.path as string) && Number.isSafeInteger(entry.bytes) && (entry.bytes as number) > 0, 'MODEL_FILES');
    return entry.path;
  });
  check(new Set(artifacts).size === 5, 'MODEL_FILES');
  const policy = object(report.policy, ['device', 'batchSize', 'maxLength', 'prefix', 'pooling', 'normalization', 'attention',
    'training', 'network', 'allocatorCapScope']);
  check(policy.maxLength === 512 && policy.prefix === 'KIND_COLON_SPACE_FOR_ALL_LANGUAGES' && policy.pooling === 'ATTENTION_MASK_MEAN'
    && policy.normalization === 'L2' && policy.attention === 'eager' && policy.training === false
    && policy.network === 'LOCAL_FILES_ONLY_OFFLINE', 'E5_RECIPE');
  const inputBytes = pinned(text(manifest.inputPath, 2048), hash(manifest.inputSha256));
  const input = object(report.input, ['sha256', 'bytes', 'rows', 'queryRows', 'passageRows']);
  const rows = jsonl(inputBytes, 4096).map(value => {
    const row = object(value, ['id', 'text', 'kind']), identifier = text(row.id, 128);
    check(/^[A-Za-z0-9][A-Za-z0-9._:-]*$/u.test(identifier) && (row.kind === 'query' || row.kind === 'passage'), 'E5_INPUT');
    return { id: identifier, text: text(row.text, row.kind === 'query' ? 256 : 4096), kind: row.kind };
  });
  const queryRows = rows.filter(row => row.kind === 'query').length;
  check(input.sha256 === manifest.inputSha256 && input.bytes === inputBytes.length && input.rows === rows.length
    && input.queryRows === queryRows && input.passageRows === rows.length - queryRows
    && new Set(rows.map(row => row.id)).size === rows.length, 'E5_INPUT_REPORT');
  const expected = new Map(retrievalEmbeddingInput(prepared).map(row => [row.id, row]));
  const consumed = new Set<string>();
  for (const row of rows) {
    const wanted = expected.get(row.id);
    if (wanted) {
      check(row.text === wanted.text && row.kind === wanted.kind, 'E5_TEXT_BINDING'); consumed.add(row.id);
    } else {
      // Full-300 bank may serve native4-298. Extra passages could enlarge its corpus and are refused.
      check(prepared.pool === 'native4' && row.kind === 'query' && row.id.startsWith('q:'), 'E5_EXTRA_ROW');
    }
  }
  check(consumed.size === expected.size, 'E5_MISSING_ROW');
  const output = object(report.output, ['path', 'bytes', 'sha256', 'shape', 'dtype']);
  const shape = list(output.shape, 2);
  check(output.path === 'embeddings.jsonl' && output.dtype === 'float32' && shape.length === 2
    && shape[0] === rows.length && shape[1] === 384, 'E5_SHAPE');
  const outputBytes = pinned(join(runDirectory, 'embeddings.jsonl'), hash(output.sha256), 128 * 1024 * 1024);
  check(output.bytes === outputBytes.length, 'E5_OUTPUT_BYTES');
  const vectors = new Map<string, readonly number[]>(), outputs = jsonl(outputBytes, 4096);
  check(outputs.length === rows.length, 'E5_OUTPUT_ROWS');
  outputs.forEach((value, ordinal) => {
    const row = object(value, ['id', 'embedding']); check(row.id === rows[ordinal]!.id, 'E5_OUTPUT_ORDER');
    const embedding = vector(row.embedding); check(embedding.every(coordinate => Math.fround(coordinate) === coordinate), 'E5_FLOAT32');
    vectors.set(row.id as string, embedding);
  });
  return { modelManifestSha256, workerSha256, vectors };
}

function loadPrepared(directory: string): PreparedRetrieval {
  const path = existingPath(directory, true, true), receipt = parse(bytes(join(path, 'result.json'), 1024 * 1024));
  check(receipt !== null && typeof receipt === 'object', 'PREPARE_RECEIPT');
  const row = receipt as Record<string, unknown>;
  check(row.status === 'complete' && row.phase === 'prepare' && row.files !== null && typeof row.files === 'object', 'PREPARE_RECEIPT');
  const files = row.files as Record<string, unknown>;
  return checkedPrepared(parse(pinned(join(path, 'prepared.json'), hash(files['prepared.json']))));
}
function argumentsFor(argv: readonly string[]) {
  const phase = argv[0]; check(phase === 'prepare' || phase === 'fit' || phase === 'rank', 'PHASE');
  const entries = new Map<string, string>();
  for (let i = 1; i < argv.length; i += 2) {
    const key = argv[i]!, value = argv[i + 1];
    check(key.startsWith('--') && value !== undefined && !value.startsWith('--') && !entries.has(key.slice(2)), 'ARGUMENTS');
    entries.set(key.slice(2), value);
  }
  const common = ['prepared', 'vectors-manifest', 'vectors-manifest-sha256', 'output-dir'];
  const required = phase === 'prepare' ? ['memories', 'queries', 'pool', 'snapshot-as-of', 'output-dir']
    : phase === 'fit' ? [...common, 'labels', 'labels-sha256', 'fit-options', 'fit-options-sha256'] : [...common, 'mode'];
  const optional = phase === 'rank' ? ['policy', 'policy-sha256'] : [];
  check(required.every(key => entries.has(key)) && [...entries.keys()].every(key => required.includes(key) || optional.includes(key)), 'ARGUMENTS');
  check(entries.has('policy') === entries.has('policy-sha256'), 'ARGUMENTS');
  return { phase, get: (key: string) => entries.get(key)!, has: (key: string) => entries.has(key) };
}
/** No raw gold-query parser exists here. Fit accepts only an independently projected label file. */
export function runMemoryRetrievalEval(argv: readonly string[]): number {
  let output: string | undefined;
  try {
    const args = argumentsFor(argv), requested = args.get('output-dir');
    check(isAbsolute(requested), 'ABSOLUTE_PATH');
    const parent = existingPath(dirname(requested), true, true);
    check(!existsSync(requested) && canonical(dirname(resolve(requested))) === canonical(parent), 'OUTPUT_EXISTS');
    const temp = ['TEMP', 'TMP', 'TMPDIR'].map(key => existingPath(process.env[key] ?? '', true, true));
    check(temp.every(value => canonical(value) === canonical(temp[0]!)), 'TEMP_BINDING');
    mkdirSync(requested); output = resolve(requested);
    writeJson(join(output, 'INDEX.json'), { format: 'memory-retrieval-eval-index-v1', phase: args.phase,
      sourceSha256: digest(bytes(fileURLToPath(import.meta.url), 1024 * 1024, false)), startedAt: new Date().toISOString(),
      scope: 'OFFLINE_DEVELOPMENT_NOT_SEALED_OR_NATIVE_AUTHORIZATION', completion: 'result.json' });
    let report: Record<string, unknown>, outputNames: string[];
    if (args.phase === 'prepare') {
      const memoryBytes = bytes(args.get('memories'), 16 * 1024 * 1024, false);
      const queryBytes = bytes(args.get('queries'), 4 * 1024 * 1024, false);
      const prepared = prepareRetrieval(jsonl(memoryBytes, 10_000), jsonl(queryBytes, 2000), pool(args.get('pool')),
        args.get('snapshot-as-of'), { memoriesSha256: digest(memoryBytes), queriesSha256: digest(queryBytes) });
      writeJson(join(output, 'prepared.json'), prepared);
      const embeddingRows = retrievalEmbeddingInput(prepared);
      const encoded = embeddingRows.map(row => JSON.stringify(row)).join('\n') + '\n';
      check(Buffer.byteLength(encoded) <= 16 * 1024 * 1024, 'E5_INPUT_SIZE');
      writeFileSync(join(output, 'embedding-input.jsonl'), encoded, { flag: 'wx' });
      report = { pool: prepared.pool, inputs: prepared.inputs, snapshotAsOfMs: prepared.snapshotAsOfMs,
        sourceMemories: prepared.sourceMemoryCount, revoked: prepared.revokedIds.length, eligibleMemories: prepared.memories.length,
        queries: prepared.queries.length, embeddingRows: embeddingRows.length, validityFeature: 'NOT_IMPLEMENTED_IN_V1' };
      outputNames = ['prepared.json', 'embedding-input.jsonl'];
    } else {
      const prepared = loadPrepared(args.get('prepared'));
      const bank = loadRetrievalVectorBank(prepared, args.get('vectors-manifest'), args.get('vectors-manifest-sha256'));
      const inputPins = { preparedSha256: digest(bytes(join(args.get('prepared'), 'prepared.json'), 16 * 1024 * 1024)),
        vectorsManifestSha256: hash(args.get('vectors-manifest-sha256')) };
      if (args.phase === 'fit') {
        const labels = parse(pinned(args.get('labels'), args.get('labels-sha256')));
        const options = parse(pinned(args.get('fit-options'), args.get('fit-options-sha256'), 64 * 1024));
        const fitted = fitRetrieval(prepared, bank, labels, options);
        writeJson(join(output, 'policy.json'), fitted.artifact);
        report = { pool: prepared.pool, inputs: { ...inputPins, labelsSha256: hash(args.get('labels-sha256')),
          fitOptionsSha256: hash(args.get('fit-options-sha256')) }, qualification: fitted.status, fit: fitted.report };
        outputNames = ['policy.json'];
      } else {
        const rawPolicy = args.has('policy') ? parse(pinned(args.get('policy'), args.get('policy-sha256'), 1024 * 1024)) : undefined;
        const mode = args.get('mode') as MemoryHybridMode;
        const ranked = rankRetrieval(prepared, bank, mode, rawPolicy);
        writeJsonl(join(output, 'results.jsonl'), ranked.results);
        writeJsonl(join(output, 'diagnostics.jsonl'), ranked.diagnostics);
        report = { pool: prepared.pool, mode, inputs: { ...inputPins, policySha256: args.has('policy') ? hash(args.get('policy-sha256')) : null },
          queries: prepared.queries.length, resultRows: ranked.results.length, abstained: ranked.results.filter(row => row.abstain).length,
          calibration: ranked.calibration, interpretation: 'DEVELOPMENT_DIAGNOSTIC_NOT_INDEPENDENT_QUALITY_ACCEPTANCE' };
        outputNames = ['results.jsonl', 'diagnostics.jsonl'];
      }
    }
    const files = Object.fromEntries(outputNames.map(name => [name, digest(bytes(join(output!, name), 128 * 1024 * 1024))]));
    writeJson(join(output, 'result.json'), { status: 'complete', phase: args.phase, ...report, files });
    process.stdout.write(JSON.stringify({ status: 'complete', phase: args.phase }) + '\n'); return 0;
  } catch (error) {
    const code = error instanceof Error && /^MEMORY_(?:EVAL|HYBRID)_[A-Z0-9_]+$/u.test(error.message) ? error.message : 'MEMORY_EVAL_FAILED';
    if (output !== undefined) {
      try { writeJson(join(output, 'result.json'), { status: 'failed', code }); } catch { /* Preserve original failure and any existing receipt. */ }
    }
    process.stderr.write(JSON.stringify({ status: 'failed', code }) + '\n'); return 1;
  }
}
if (process.argv[1] !== undefined && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  process.exitCode = runMemoryRetrievalEval(process.argv.slice(2));
