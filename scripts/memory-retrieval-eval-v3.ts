/** Offline v3 fit/rank over original prepared inputs and saved vectors; no model or scorer execution.
 * fit/rank --encoder e5|qwen --prepared DIR --prepared-sha256 PIN --vectors-manifest FILE
 * --vectors-manifest-sha256 PIN --output-dir NEW. Fit adds pinned labels/options; rank adds mode/policy.
 * Encoder-specific verified banks and source-bound policies are never interchangeable.
 * prepare-rerank writes plan.json/pairs.jsonl for the fixed Qwen/BM25 union.
 * calibrate-rerank adds --plan/--plan-sha256 and the original pinned labels/options.
 * rank-rerank adds --plan/--plan-sha256, --arm qwen-union|rrf|raw|context and optional pinned policy.
 * Worker evidence (all together): --worker-input/--worker-input-sha256, --worker-output,
 * --worker-report-sha256, --reranker-worker-sha256, --model-manifest/--model-manifest-sha256.
 * fit-rerank-fusion additionally requires --ablation and pinned labels/options/worker evidence.
 * rank-rerank-fusion requires pinned policy/worker evidence; both retain original plan binding.
 * fit and fit-rerank-fusion run their respective offline optimizers; no phase executes a model or quality scorer. */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadRetrievalVectorBank, prepareRetrieval } from './memory-retrieval-eval.ts';
import { loadQwenRetrievalVectorBank } from './memory-qwen-vector-bank.ts';
import { FUSION_RECIPE, FUSION_THRESHOLDS, fusionMask, checkedFusionModel, fitMemoryRerankFusion, rankFusionQuery } from '../src/memory-rerank-fusion.ts';
import type { FusionAblation, FusionExample, FusionModel, FusionQuery } from '../src/memory-rerank-fusion.ts';
import type { PreparedRetrieval, PublicMemory, PublicQuery, RetrievalResult, RetrievalVectorBank } from './memory-retrieval-eval.ts';
import { buildMemoryHybridIndex, calibrateMemoryRankObservations, fitMemoryHybridPolicyAcrossPools, rankMemoryHybrid } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridFitOptions, MemoryHybridMode, MemoryHybridPolicyV3, MemoryHybridPoolV3,
  MemoryHybridPooledDevelopmentExample, MemoryHybridCalibration, MemoryRankObservation } from '../src/memory-hybrid-retrieval.ts';

export type RetrievalV3Encoder = 'e5' | 'qwen';
const E5 = { encoder: 'e5', modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  representation: 'E5_PREFIX_MASKED_MEAN_L2_512_FP32_384' } as const;
const QWEN = { encoder: 'qwen', modelId: 'Qwen/Qwen3-Embedding-0.6B', revision: '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
  representation: 'QWEN3_INSTRUCT_LAST_NONPAD_FIRST384_FP16_F32L2_512' } as const;
const HASH_KEYS = ['modelManifestSha256', 'workerSha256', 'consumerSha256', 'rankerSha256', 'legacyConsumerSha256'] as const;
const RECEIPT_KEYS = ['manifestSha256', 'inputSha256', 'outputSha256', 'indexSha256', 'reportSha256'] as const;
type CommonBinding = Readonly<Record<typeof HASH_KEYS[number], string>>;
type Binding = (typeof E5 & CommonBinding)
  | (typeof QWEN & CommonBinding & Readonly<{ qwenVectorBankLoaderSha256: string }>);
type Receipt = Readonly<Record<typeof RECEIPT_KEYS[number], string>>;
type QwenReceipt = Receipt & Readonly<{ launcherIndexSha256: string; launcherResultSha256: string }>;
export type RetrievalV3Bank = Readonly<{ binding: Binding; receipt: Receipt | QwenReceipt; vectors: RetrievalVectorBank['vectors'] }>;
export type RetrievalV3Policy = Readonly<{ format: 'memory-retrieval-v3-policy-v1'; binding: Binding;
  fitInputs: PreparedRetrieval['inputs']; semanticFamilyMapSha256: string; fitBank: RetrievalV3Bank['receipt']; policy: MemoryHybridPolicyV3 }>;
const OPTION_KEYS = ['epochs', 'learningRate', 'l2', 'maxNegativesPerQuery', 'minimumAnswerableCoverage', 'minimumNoAnswerRejection', 'maximumWrongTopRate'];
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
function requireValue(value: unknown, code: string): asserts value { if (!value) throw new Error('MEMORY_V3_' + code); }
function hash(value: unknown): string { requireValue(typeof value === 'string' && /^[a-f0-9]{64}$/u.test(value), 'HASH'); return value; }
function fields(value: unknown, keys: readonly string[]): Record<string, unknown> {
  requireValue(value !== null && typeof value === 'object' && !Array.isArray(value)
    && Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key)), 'FIELDS');
  return value as Record<string, unknown>;
}
function rows(value: unknown, maximum: number): readonly unknown[] { requireValue(Array.isArray(value) && value.length <= maximum, 'ROWS'); return value; }
function identifier(value: unknown): string {
  requireValue(typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$/u.test(value), 'ID'); return value;
}
function string(value: unknown): string { requireValue(typeof value === 'string' && value.length > 0, 'STRING'); return value; }
function encoder(value: unknown): RetrievalV3Encoder {
  requireValue(value === 'e5' || value === 'qwen', 'ENCODER'); return value;
}
function emptyNativeQueries(originals: readonly Record<string, unknown>[]): readonly PublicQuery[] {
  // Original prepare requires a nonempty source corpus, but its post-revocation
  // native prepared artifact can have no live memories. Validate queries without fabricating a record.
  requireValue(originals.length > 0, 'EMPTY_QUERIES');
  const queries = originals.map((row): PublicQuery => {
    requireValue(row.lang === 'zh' || row.lang === 'en' || row.lang === 'ja', 'QUERY_LANGUAGE');
    requireValue(typeof row.text === 'string' && row.text.trim().length > 0 && row.text.length <= 256
      && !row.text.includes('\0') && Buffer.from(row.text, 'utf8').toString('utf8') === row.text, 'QUERY_TEXT');
    const day = typeof row.asOf === 'string' ? Date.parse(row.asOf + 'T00:00:00.000Z') : NaN;
    requireValue(typeof row.asOf === 'string' && /^\d{4}-\d{2}-\d{2}$/u.test(row.asOf) && Number.isFinite(day)
      && new Date(day).toISOString().slice(0, 10) === row.asOf, 'QUERY_DATE');
    return { queryId: identifier(row.queryId), lang: row.lang, text: row.text, asOf: row.asOf };
  });
  requireValue(new Set(queries.map(row => row.queryId)).size === queries.length, 'DUPLICATE_QUERY'); return queries;
}
function checkedPrepared(raw: unknown): PreparedRetrieval {
  const value = fields(raw, ['format', 'pool', 'snapshotAsOfMs', 'inputs', 'sourceMemoryCount', 'revokedIds', 'memories', 'queries']);
  requireValue(value.format === 'memory-retrieval-prepared-v1' && (value.pool === 'full' || value.pool === 'native4')
    && Number.isSafeInteger(value.snapshotAsOfMs) && (value.snapshotAsOfMs as number) >= 0, 'PREPARED');
  const input = fields(value.inputs, ['memoriesSha256', 'queriesSha256']);
  const originals = rows(value.queries, 2000).map(row => fields(row,
    value.pool === 'full' ? ['queryId', 'lang', 'text', 'asOf'] : ['queryId', 'lang', 'text', 'asOf', 'grant']));
  const memories = rows(value.memories, 10_000), snapshot = new Date(value.snapshotAsOfMs as number).toISOString();
  const inputs = { memoriesSha256: hash(input.memoriesSha256), queriesSha256: hash(input.queriesSha256) };
  // Reuse the original parser whenever live memories exist; preserve its full-pool behavior.
  const checked: PreparedRetrieval = value.pool === 'native4' && memories.length === 0
    ? { format: 'memory-retrieval-prepared-v1', pool: 'native4', snapshotAsOfMs: value.snapshotAsOfMs as number,
      inputs, sourceMemoryCount: 0, revokedIds: [], memories: [], queries: emptyNativeQueries(originals) }
    : prepareRetrieval(memories, originals.map(({ grant: _grant, ...query }) => query), 'full', snapshot, inputs);
  requireValue(checked.revokedIds.length === 0, 'PREPARED_REVOKED_ROW');
  const revokedIds = rows(value.revokedIds, 10_000).map(identifier), members = new Set([...checked.memories.map(row => row.memoryId), ...revokedIds]);
  requireValue(members.size === checked.memories.length + revokedIds.length && value.sourceMemoryCount === members.size, 'PREPARED_COUNTS');
  const queries = checked.queries.map((row, i): PublicQuery => {
    if (value.pool === 'full') return row;
    const grant = rows(originals[i]!.grant, 4).map(identifier);
    requireValue(new Set(grant).size === grant.length && grant.every(id => members.has(id)), 'GRANT'); return { ...row, grant };
  });
  return { ...checked, pool: value.pool, sourceMemoryCount: members.size, revokedIds, queries };
}
function checkedBinding(value: unknown, selected: RetrievalV3Encoder): Record<string, unknown> {
  const identity = selected === 'e5' ? E5 : QWEN;
  const hashes = [...HASH_KEYS, ...(selected === 'qwen' ? ['qwenVectorBankLoaderSha256'] : [])];
  const binding = fields(value, [...Object.keys(identity), ...hashes]);
  requireValue(Object.entries(identity).every(([key, expected]) => binding[key] === expected), 'ENCODER_BINDING');
  hashes.forEach(key => hash(binding[key])); return binding;
}
function receiptKeys(selected: RetrievalV3Encoder): readonly string[] {
  return [...RECEIPT_KEYS, ...(selected === 'qwen' ? ['launcherIndexSha256', 'launcherResultSha256'] : [])];
}
function boundBank(bank: RetrievalV3Bank): void {
  const selected = encoder(bank.binding.encoder); checkedBinding(bank.binding, selected);
  const receipt = fields(bank.receipt, receiptKeys(selected));
  Object.values(receipt).forEach(hash);
}
const epochDay = (date: string) => Date.parse(date + 'T00:00:00.000Z') / 86_400_000;
function context(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank) {
  const prepared = checkedPrepared(preparedInput); boundBank(bank);
  const vector = (id: string) => { const value = bank.vectors.get(id); requireValue(value !== undefined, 'VECTOR_MISSING'); return value; };
  const candidates = prepared.memories.map(row => ({ ref: { id: row.memoryId, revision: 1 }, text: row.statement, language: row.lang,
    embedding: vector('m:' + row.memoryId), metadata: { recordedAtMs: Date.parse(row.createdAt), importance: null, sourceReliability: null },
    validity: row.validFrom === null && row.validTo === null ? null
      : { fromDay: row.validFrom === null ? null : epochDay(row.validFrom), throughDay: row.validTo === null ? null : epochDay(row.validTo) } }));
  const pool: MemoryHybridPoolV3 = prepared.pool === 'full' ? { kind: 'full', expectedSize: candidates.length } : { kind: 'native-4' };
  const full = prepared.pool === 'full' ? buildMemoryHybridIndex(candidates) : null;
  const examples = prepared.queries.map(row => ({ queryId: row.queryId,
    index: full ?? buildMemoryHybridIndex(candidates.filter(candidate => row.grant!.includes(candidate.ref.id))),
    query: { text: row.text, embedding: vector('q:' + row.queryId), asOfMs: prepared.snapshotAsOfMs, referenceDay: epochDay(row.asOf), limit: 10 } }));
  // No concept/mm source is enabled by this consumer; absent features remain unknown in the core.
  return { prepared, pool, examples };
}
function development(prepared: PreparedRetrieval, examples: ReturnType<typeof context>['examples'], rawLabels: unknown, rawOptions: unknown) {
  const labels = fields(rawLabels, ['format', 'pool', 'queriesSha256', 'semanticFamilyMapSha256', 'examples']);
  requireValue(labels.format === 'memory-retrieval-label-projection-v1' && labels.pool === prepared.pool
    && labels.queriesSha256 === prepared.inputs.queriesSha256, 'LABEL_BINDING');
  const semanticFamilyMapSha256 = hash(labels.semanticFamilyMapSha256), options = fields(rawOptions, OPTION_KEYS);
  requireValue(OPTION_KEYS.every(key => typeof options[key] === 'number' && Number.isFinite(options[key])), 'OPTIONS');
  const byQuery = new Map(examples.map(row => [row.queryId, row])), seen = new Set<string>();
  const training: MemoryHybridPooledDevelopmentExample[] = rows(labels.examples, 2000).map(raw => {
    const row = fields(raw, ['queryId', 'familyId', 'partition', 'relevantMemoryIds']), queryId = identifier(row.queryId);
    const example = byQuery.get(queryId); requireValue(example !== undefined && !seen.has(queryId), 'LABEL_QUERY'); seen.add(queryId);
    const familyId = string(row.familyId); requireValue(familyId.length <= 128, 'FAMILY');
    const partition = createHash('sha256').update('MEM-RET-v1:20261105:' + familyId, 'utf8').digest().readUInt32BE(0) % 10 < 7 ? 'fit' : 'calibration';
    requireValue(row.partition === partition, 'FROZEN_FAMILY_SPLIT');
    return { index: example.index, query: example.query, familyId, partition,
      relevantRefs: rows(row.relevantMemoryIds, 100).map(id => ({ id: identifier(id), revision: 1 })) };
  });
  requireValue(seen.size === examples.length, 'LABEL_COVERAGE');
  return { training, queryIds: [...seen], options: options as unknown as MemoryHybridFitOptions, semanticFamilyMapSha256 };
}
export function fitMemoryRetrievalV3(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, rawLabels: unknown, rawOptions: unknown) {
  const { prepared, pool, examples } = context(preparedInput, bank);
  const { training, options, semanticFamilyMapSha256 } = development(prepared, examples, rawLabels, rawOptions);
  const fitted = fitMemoryHybridPolicyAcrossPools(training, { ...options, version: 3, pool });
  const artifact: RetrievalV3Policy = { format: 'memory-retrieval-v3-policy-v1', binding: { ...bank.binding },
    fitInputs: prepared.inputs, semanticFamilyMapSha256, fitBank: { ...bank.receipt }, policy: fitted.policy };
  return { artifact, report: fitted.report, status: fitted.status };
}
export function rankMemoryRetrievalV3(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, mode: MemoryHybridMode, rawPolicy?: unknown) {
  const { pool, examples } = context(preparedInput, bank); let policy: MemoryHybridPolicyV3 | undefined;
  if (rawPolicy !== undefined) {
    const artifact = fields(rawPolicy, ['format', 'binding', 'fitInputs', 'semanticFamilyMapSha256', 'fitBank', 'policy']);
    const binding = checkedBinding(artifact.binding, bank.binding.encoder);
    const currentBinding = checkedBinding(bank.binding, bank.binding.encoder);
    requireValue(artifact.format === 'memory-retrieval-v3-policy-v1'
      && Object.keys(currentBinding).every(key => binding[key] === currentBinding[key]), 'POLICY_BINDING');
    // Training-bank hashes are provenance; a new evaluation corpus is allowed under the same encoder/source/pool contract.
    const inputs = fields(artifact.fitInputs, ['memoriesSha256', 'queriesSha256']); Object.values(inputs).forEach(hash);
    hash(artifact.semanticFamilyMapSha256);
    Object.values(fields(artifact.fitBank, receiptKeys(bank.binding.encoder))).forEach(hash);
    policy = artifact.policy as MemoryHybridPolicyV3;
  }
  const diagnostics = examples.map(row => ({ queryId: row.queryId, candidateCount: row.index.size,
    ...rankMemoryHybrid(row.index, row.query, policy === undefined ? { mode, version: 3, pool } : { mode, version: 3, pool, policy }) }));
  const results: RetrievalResult[] = diagnostics.map(row => ({ queryId: row.queryId, ranked: row.hits.map(hit => hit.ref.id), abstain: row.status === 'rejected' }));
  return { results, diagnostics, calibration: policy === undefined ? 'UNCALIBRATED_BASELINE' : policy.calibration[mode].status };
}

// Explicit offline reranking experiment. The original fit/rank entry points do not select this path.
export const MEMORY_RERANK_MODEL = { modelId: 'BAAI/bge-reranker-v2-m3', revision: '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e' } as const;
export const MEMORY_RERANK_TEMPLATE = { version: 'memory-bge-reranker-template-v1',
  sha256: 'eba8712559f9cb5d1a407c6411305733d9a4846315f23f7f9433990e5da0c968' } as const;
export const MEMORY_RERANK_RECIPE = { batchSize: 2, maxLength: 1024, dtype: 'float16', attnImplementation: 'eager', device: 'cuda:0',
  padding: 'max_length', paddingSide: 'right', truncation: false, rawQueryMaxTokens: 384, bodyMaxTokens: 384,
  contextQueryMaxTokens: 464, contextDocumentMaxTokens: 556, specialTokens: 4, allocatorLimitBytes: 3221225472, hardTimeoutSeconds: 1800 } as const;
const RERANK_SELECTION = { denseTop: 20, lexicalTop: 20, rrfK: 60, limit: 10, unionOrder: 'DENSE_THEN_NEW_LEXICAL' } as const;
const RERANK_ARMS = ['qwen-union', 'rrf', 'raw', 'context'] as const;
export type MemoryRerankArm = typeof RERANK_ARMS[number];
type PairArm = 'raw' | 'context';
export type MemoryRerankPair = Readonly<{ pairId: string; queryId: string; memoryId: string; revision: 1; queryText: string;
  asOf: string; statement: string; kind: PublicMemory['kind']; createdAt: string; validFrom: string | null; validTo: string | null }>;
type RerankCandidate = Readonly<{ pairId: string; memoryId: string; revision: 1; denseRank: number | null;
  lexicalRank: number | null; denseScore: number; rrf: number }>;
export type MemoryRerankPlan = Readonly<{ format: 'memory-retrieval-rerank-plan-v1'; binding: Binding; bank: RetrievalV3Bank['receipt'];
  preparedSha256: string; inputs: PreparedRetrieval['inputs']; snapshotAsOfMs: number; pool: MemoryHybridPoolV3;
  selection: typeof RERANK_SELECTION; pairsSha256: string;
  queries: readonly Readonly<{ queryId: string; eligibleCount: number; candidates: readonly RerankCandidate[] }>[] }>;
export type MemoryRerankPreparation = Readonly<{ plan: MemoryRerankPlan; pairs: readonly MemoryRerankPair[] }>;
type RerankerBinding = Readonly<{ workerSha256: string; modelManifestSha256: string; model: typeof MEMORY_RERANK_MODEL;
  template: typeof MEMORY_RERANK_TEMPLATE; recipe: typeof MEMORY_RERANK_RECIPE }>;
type WindowObservation = Readonly<{ bodyTruncated: boolean | null; bodyWindowSha256: string | null }>;
export type MemoryRerankScores = Readonly<{ binding: RerankerBinding; reportStatus: 'complete' | 'partial' | 'failed';
  receipt: Readonly<{ inputSha256: string; reportSha256: string; outputSha256: string | null }>;
  scores: Readonly<Record<PairArm, ReadonlyMap<string, number>>>;
  windows: Readonly<Record<PairArm, ReadonlyMap<string, WindowObservation>>> }>;
type ArmCalibration = MemoryHybridCalibration | Readonly<{ status: 'INCOMPLETE'; minimumTopScore: null; minimumGap: null; counts: null }>;
export type MemoryRerankPolicy = Readonly<{ format: 'memory-retrieval-rerank-policy-v1'; binding: Binding; pool: MemoryHybridPoolV3;
  selection: typeof RERANK_SELECTION; semanticFamilyMapSha256: string; calibrationPlanSha256: string;
  calibrationBank: RetrievalV3Bank['receipt']; reranker: RerankerBinding | null; calibration: Readonly<Record<MemoryRerankArm, ArmCalibration>> }>;
const rowBytes = (values: readonly unknown[]) => Buffer.from(values.length ? values.map(value => JSON.stringify(value)).join('\n') + '\n' : '', 'utf8');
const pairIdFor = (queryId: string, memoryId: string) => sha(JSON.stringify([queryId, memoryId, 1]));
const planPin = (plan: MemoryRerankPlan) => sha(JSON.stringify(plan));
function sameObject(actual: unknown, expected: Readonly<Record<string, unknown>>, code: string): void {
  const checked = fields(actual, Object.keys(expected));
  requireValue(Object.entries(expected).every(([key, value]) => checked[key] === value), code);
}
export function prepareMemoryRerank(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, preparedSha256: string): MemoryRerankPreparation {
  requireValue(bank.binding.encoder === 'qwen', 'RERANK_ENCODER');
  const { prepared, pool, examples } = context(preparedInput, bank), pairs: MemoryRerankPair[] = [];
  const memories = new Map(prepared.memories.map(row => [row.memoryId, row]));
  const queries = examples.map((example, i) => {
    // Both searches use the original complete per-query index. BM25 is not refitted on the shortlist.
    const query = { ...example.query, limit: 20 };
    const dense = rankMemoryHybrid(example.index, query, { mode: 'dense', version: 3, pool }).ranked;
    const lexical = rankMemoryHybrid(example.index, query, { mode: 'lexical', version: 3, pool }).ranked;
    const denseRanks = new Map(dense.map((hit, n) => [hit.ref.id, n + 1])), lexicalRanks = new Map(lexical.map((hit, n) => [hit.ref.id, n + 1]));
    const union = [...dense, ...lexical.filter(hit => !denseRanks.has(hit.ref.id))], original = prepared.queries[i]!;
    const candidates = union.map((hit): RerankCandidate => {
      const memory = memories.get(hit.ref.id)!, pairId = pairIdFor(original.queryId, memory.memoryId);
      pairs.push({ pairId, queryId: original.queryId, memoryId: memory.memoryId, revision: 1, queryText: original.text,
        asOf: original.asOf, statement: memory.statement, kind: memory.kind, createdAt: memory.createdAt, validFrom: memory.validFrom, validTo: memory.validTo });
      const denseRank = denseRanks.get(memory.memoryId) ?? null, lexicalRank = lexicalRanks.get(memory.memoryId) ?? null;
      return { pairId, memoryId: memory.memoryId, revision: 1, denseRank, lexicalRank, denseScore: hit.denseScore,
        rrf: (denseRank === null ? 0 : 1 / (60 + denseRank)) + (lexicalRank === null ? 0 : 1 / (60 + lexicalRank)) };
    });
    return { queryId: original.queryId, eligibleCount: example.index.size, candidates };
  });
  requireValue(pairs.length <= 13192, 'RERANK_PAIR_LIMIT');
  return { pairs, plan: { format: 'memory-retrieval-rerank-plan-v1', binding: { ...bank.binding }, bank: { ...bank.receipt },
    preparedSha256: hash(preparedSha256), inputs: prepared.inputs, snapshotAsOfMs: prepared.snapshotAsOfMs, pool,
    selection: RERANK_SELECTION, pairsSha256: sha(rowBytes(pairs)), queries } };
}
function armRanking(preparation: MemoryRerankPreparation, arm: MemoryRerankArm, evidence?: MemoryRerankScores) {
  requireValue(RERANK_ARMS.includes(arm), 'RERANK_ARM');
  const neural = arm === 'raw' || arm === 'context';
  if (neural && evidence) for (const pair of preparation.pairs) {
    const value = evidence.scores[arm].get(pair.pairId);
    requireValue(value === undefined || (Number.isFinite(value) && Math.fround(value) === value), 'RERANK_SCORE');
  }
  const complete = !neural || preparation.pairs.every(pair => evidence?.scores[arm].has(pair.pairId));
  const queries = preparation.plan.queries.map(query => {
    const available = !neural || query.candidates.every(row => evidence?.scores[arm].has(row.pairId));
    const ordered = available ? query.candidates.map((candidate, ordinal) => ({ ...candidate, ordinal,
      score: arm === 'qwen-union' ? candidate.denseScore : arm === 'rrf' ? candidate.rrf : evidence!.scores[arm].get(candidate.pairId)!,
      ...(neural ? evidence?.windows[arm].get(candidate.pairId) : {}) })) : [];
    if (arm !== 'qwen-union') ordered.sort((a, b) => b.score - a.score || b.rrf - a.rrf || a.ordinal - b.ordinal);
    return { queryId: query.queryId, eligibleCount: query.eligibleCount, candidateCount: query.candidates.length, complete: available,
      top: ordered[0]?.score ?? null, gap: ordered.length > 1 ? ordered[0]!.score - ordered[1]!.score : 0, ordered };
  });
  return { complete, queries };
}
function rerankPolicy(raw: unknown, preparation: MemoryRerankPreparation, evidence: MemoryRerankScores | undefined, arm: MemoryRerankArm): ArmCalibration {
  const value = fields(raw, ['format', 'binding', 'pool', 'selection', 'semanticFamilyMapSha256', 'calibrationPlanSha256', 'calibrationBank', 'reranker', 'calibration']);
  requireValue(value.format === 'memory-retrieval-rerank-policy-v1', 'RERANK_POLICY');
  sameObject(value.binding, preparation.plan.binding, 'RERANK_POLICY_BINDING'); sameObject(value.pool, preparation.plan.pool, 'RERANK_POLICY_POOL');
  sameObject(value.selection, RERANK_SELECTION, 'RERANK_SELECTION'); hash(value.semanticFamilyMapSha256); hash(value.calibrationPlanSha256);
  Object.values(fields(value.calibrationBank, receiptKeys('qwen'))).forEach(hash);
  if (arm === 'raw' || arm === 'context') requireValue(evidence !== undefined
    && JSON.stringify(value.reranker) === JSON.stringify(evidence.binding), 'RERANK_POLICY_WORKER');
  const all = fields(value.calibration, RERANK_ARMS), selected = fields(all[arm], ['status', 'minimumTopScore', 'minimumGap', 'counts']);
  requireValue(['QUALIFIED', 'NO_QUALIFIED_POLICY', 'INCOMPLETE'].includes(String(selected.status)), 'RERANK_POLICY_CALIBRATION');
  if (selected.status === 'QUALIFIED') requireValue(typeof selected.minimumTopScore === 'number' && Number.isFinite(selected.minimumTopScore)
    && typeof selected.minimumGap === 'number' && Number.isFinite(selected.minimumGap) && selected.minimumGap >= 0, 'RERANK_POLICY_CALIBRATION');
  else requireValue(selected.minimumTopScore === null && selected.minimumGap === null && selected.counts === null, 'RERANK_POLICY_CALIBRATION');
  return selected as unknown as ArmCalibration;
}
export function rankMemoryRerank(preparation: MemoryRerankPreparation, arm: MemoryRerankArm, evidence?: MemoryRerankScores, rawPolicy?: unknown) {
  const ranking = armRanking(preparation, arm, evidence);
  const policy = rawPolicy === undefined ? undefined : rerankPolicy(rawPolicy, preparation, evidence, arm);
  const results: RetrievalResult[] = [], calibratedResults: RetrievalResult[] = [];
  const diagnostics = ranking.queries.map(row => {
    const ranked = row.ordered.slice(0, RERANK_SELECTION.limit);
    results.push({ queryId: row.queryId, ranked: ranked.map(hit => hit.memoryId), abstain: ranked.length === 0 });
    const accepted = ranking.complete && policy?.status === 'QUALIFIED' && row.top !== null
      && row.top >= policy.minimumTopScore! && row.gap >= policy.minimumGap!;
    const hits = accepted ? ranked.filter(hit => hit.score >= policy.minimumTopScore!).map(hit => hit.memoryId) : [];
    calibratedResults.push({ queryId: row.queryId, ranked: hits, abstain: !accepted });
    return { ...row, ordered: ranked, rejection: !row.complete ? 'INCOMPLETE' : !row.ordered.length ? 'EMPTY_CANDIDATES'
      : policy === undefined ? 'UNCALIBRATED' : !ranking.complete ? 'INCOMPLETE' : accepted ? null : policy.status === 'QUALIFIED' ? 'BELOW_THRESHOLD' : policy.status };
  });
  return { status: ranking.complete ? 'complete' as const : 'INCOMPLETE' as const,
    calibration: ranking.complete ? policy?.status ?? 'UNCALIBRATED_BASELINE' : 'INCOMPLETE', results, calibratedResults, diagnostics };
}
export function calibrateMemoryRerank(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, preparedSha256: string,
  rawLabels: unknown, rawOptions: unknown, evidence?: MemoryRerankScores) {
  const preparedContext = context(preparedInput, bank), preparation = prepareMemoryRerank(preparedInput, bank, preparedSha256);
  const { training, queryIds, options, semanticFamilyMapSha256 } = development(preparedContext.prepared, preparedContext.examples, rawLabels, rawOptions);
  const live = new Set(preparedContext.prepared.memories.map(row => row.memoryId));
  const labels = new Map(training.map((row, i) => {
    const query = preparedContext.prepared.queries.find(value => value.queryId === queryIds[i])!;
    const relevant = new Set(row.relevantRefs.map(ref => ref.id));
    requireValue(relevant.size === row.relevantRefs.length && [...relevant].every(id => live.has(id)
      && (preparedContext.prepared.pool === 'full' || query.grant!.includes(id))), 'RERANK_LABEL_OUTSIDE_POOL');
    return [query.queryId, { relevant, partition: row.partition, familyId: row.familyId }] as const;
  }));
  const calibrationRows = [...labels.values()].filter(row => row.partition === 'calibration');
  requireValue(calibrationRows.some(row => row.relevant.size > 0) && calibrationRows.some(row => row.relevant.size === 0), 'RERANK_CALIBRATION_CLASSES');
  const calibration = {} as Record<MemoryRerankArm, ArmCalibration>, feasibility: Record<string, unknown> = {};
  for (const arm of RERANK_ARMS) {
    const ranked = armRanking(preparation, arm, evidence);
    // All views must be complete, even if a missing score happens to belong to the fit partition.
    if (!ranked.complete) {
      calibration[arm] = { status: 'INCOMPLETE', minimumTopScore: null, minimumGap: null, counts: null };
      feasibility[arm] = { failureReason: 'INCOMPLETE', missingPairs: preparation.pairs.filter(pair => !evidence?.scores[arm as PairArm].has(pair.pairId)).length };
      continue;
    }
    const observations: MemoryRankObservation[] = ranked.queries.flatMap(row => {
      const label = labels.get(row.queryId)!;
      return label.partition === 'calibration' ? [{ top: row.top, gap: row.gap, answerable: label.relevant.size > 0,
        correct: row.ordered.length > 0 && label.relevant.has(row.ordered[0]!.memoryId) }] : [];
    });
    calibration[arm] = calibrateMemoryRankObservations(observations, options);
    const answerable = observations.filter(row => row.answerable).length, correctTop = observations.filter(row => row.correct).length;
    feasibility[arm] = { queries: observations.length, answerable, unanswerable: observations.length - answerable,
      correctTopWithoutRejection: correctTop, maximumCorrectAnswerableCoverage: correctTop / answerable,
      requiredCorrectTop: Math.ceil(options.minimumAnswerableCoverage * answerable),
      failureReason: calibration[arm].status === 'QUALIFIED' ? null : correctTop / answerable < options.minimumAnswerableCoverage ? 'RANKING_CEILING' : 'NO_FEASIBLE_THRESHOLD' };
  }
  const artifact: MemoryRerankPolicy = { format: 'memory-retrieval-rerank-policy-v1', binding: preparation.plan.binding,
    pool: preparation.plan.pool, selection: RERANK_SELECTION, semanticFamilyMapSha256, calibrationPlanSha256: planPin(preparation.plan),
    calibrationBank: bank.receipt, reranker: evidence?.binding ?? null, calibration };
  return { artifact, report: { queries: labels.size, calibrationQueries: calibrationRows.length, fitQueries: labels.size - calibrationRows.length,
    calibrationFamilies: new Set(calibrationRows.map(row => row.familyId)).size, optimizerSteps: 0, options, feasibility,
    interpretation: 'FIXED_PRETRAINED_RANKINGS; ONLY_ORIGINAL_CALIBRATION_FAMILIES; UNION_OF_GOLD_GROUPS_TOP1; ORIGINAL_SCORER_RETAINS_EVERY_GROUP',
    shortlist: { answerable: [...labels.values()].filter(row => row.relevant.size > 0).length,
      withAnyRelevantCandidate: preparation.plan.queries.filter(row => row.candidates.some(candidate => labels.get(row.queryId)!.relevant.has(candidate.memoryId))).length },
    worker: evidence?.receipt ?? null } };
}

// Opt-in fusion consumes the same prepared shortlist and worker receipts as the four original arms.
type FusionCalibration = MemoryHybridCalibration | Readonly<{ status: 'INCOMPLETE' | 'INSUFFICIENT_FIT' | 'INSUFFICIENT_CALIBRATION';
  minimumTopScore: null; minimumGap: null; counts: null }>;
export type MemoryRerankFusionPolicy = Readonly<{ format: 'memory-rerank-fusion-policy-v1'; binding: Binding; pool: MemoryHybridPoolV3;
  selection: typeof RERANK_SELECTION; fusionSourceSha256: string; semanticFamilyMapSha256: string;
  fitPlanSha256: string; fitInputs: PreparedRetrieval['inputs']; fitBank: RetrievalV3Bank['receipt'];
  labelsSha256: string; fitOptionsSha256: string; fitWorker: MemoryRerankScores['receipt']; reranker: RerankerBinding;
  thresholds: typeof FUSION_THRESHOLDS; model: FusionModel | null; calibration: FusionCalibration }>;
const fusionSourcePin = () => sha(readFileSync(fileURLToPath(new URL('../src/memory-rerank-fusion.ts', import.meta.url))));
function fusionInput(prepared: PreparedRetrieval, preparation: MemoryRerankPreparation, evidence: MemoryRerankScores) {
  const queries = new Map(prepared.queries.map(row => [row.queryId, row])), memories = new Map(prepared.memories.map(row => [row.memoryId, row]));
  const raw = armRanking(preparation, 'raw', evidence), context = armRanking(preparation, 'context', evidence);
  const complete = raw.complete && context.complete;
  const values: FusionQuery[] = preparation.plan.queries.map(row => {
    const query = queries.get(row.queryId)!;
    return { queryId: row.queryId, text: query.text, language: query.lang, referenceDay: epochDay(query.asOf),
      snapshotAsOfMs: prepared.snapshotAsOfMs, candidates: complete ? row.candidates.map(candidate => {
        const memory = memories.get(candidate.memoryId)!;
        return { memoryId: candidate.memoryId, statement: memory.statement, language: memory.lang, createdAtMs: Date.parse(memory.createdAt),
          validFromDay: memory.validFrom === null ? null : epochDay(memory.validFrom),
          validToDay: memory.validTo === null ? null : epochDay(memory.validTo), rawLogit: evidence.scores.raw.get(candidate.pairId)!,
          contextLogit: evidence.scores.context.get(candidate.pairId)!, denseScore: candidate.denseScore,
          lexicalRank: candidate.lexicalRank, rrf: candidate.rrf };
      }) : [] };
  });
  return { complete, queries: values, missingRaw: preparation.pairs.filter(pair => !evidence.scores.raw.has(pair.pairId)).length,
    missingContext: preparation.pairs.filter(pair => !evidence.scores.context.has(pair.pairId)).length };
}
export function fitMemoryRerankFusionV3(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, preparedSha256: string,
  rawLabels: unknown, rawOptions: unknown, evidence: MemoryRerankScores, ablation: FusionAblation,
  pins: Readonly<{ labelsSha256: string; fitOptionsSha256: string }>) {
  const ctx = context(preparedInput, bank), preparation = prepareMemoryRerank(preparedInput, bank, preparedSha256);
  const { training, queryIds, options, semanticFamilyMapSha256 } = development(ctx.prepared, ctx.examples, rawLabels, rawOptions);
  sameObject(options, { ...FUSION_RECIPE, ...FUSION_THRESHOLDS }, 'FUSION_OPTIONS'); fusionMask(ablation);
  const input = fusionInput(ctx.prepared, preparation, evidence), byId = new Map(input.queries.map(row => [row.queryId, row]));
  const live = new Set(ctx.prepared.memories.map(row => row.memoryId));
  const examples: FusionExample[] = training.map((row, i) => {
    const query = ctx.prepared.queries.find(value => value.queryId === queryIds[i])!, relevantMemoryIds = row.relevantRefs.map(ref => ref.id);
    requireValue(new Set(relevantMemoryIds).size === relevantMemoryIds.length && relevantMemoryIds.every(id => live.has(id)
      && (ctx.prepared.pool === 'full' || query.grant!.includes(id))), 'RERANK_LABEL_OUTSIDE_POOL');
    return { ...byId.get(query.queryId)!, familyId: row.familyId, partition: row.partition, relevantMemoryIds };
  });
  // Never drop unscored candidates or train on only the completed subset of a failed receipt.
  const fitted = input.complete ? fitMemoryRerankFusion(examples, ablation) : null;
  const model = fitted?.model ?? null, calibrationExamples = examples.filter(row => row.partition === 'calibration');
  const observations = model === null ? [] : calibrationExamples.map(row => {
    const rank = rankFusionQuery(row, model);
    return { top: rank.top, gap: rank.gap, answerable: row.relevantMemoryIds.length > 0,
      correct: rank.ordered.length > 0 && row.relevantMemoryIds.includes(rank.ordered[0]!.memoryId) };
  });
  const failure = !input.complete ? 'INCOMPLETE' : model === null ? 'INSUFFICIENT_FIT'
    : !observations.some(row => row.answerable) || !observations.some(row => !row.answerable) ? 'INSUFFICIENT_CALIBRATION' : null;
  const calibration: FusionCalibration = failure === null ? calibrateMemoryRankObservations(observations, FUSION_THRESHOLDS)
    : { status: failure, minimumTopScore: null, minimumGap: null, counts: null };
  const artifact: MemoryRerankFusionPolicy = { format: 'memory-rerank-fusion-policy-v1', binding: preparation.plan.binding,
    pool: preparation.plan.pool, selection: RERANK_SELECTION, fusionSourceSha256: fusionSourcePin(), semanticFamilyMapSha256,
    fitPlanSha256: planPin(preparation.plan), fitInputs: ctx.prepared.inputs, fitBank: bank.receipt,
    labelsSha256: hash(pins.labelsSha256), fitOptionsSha256: hash(pins.fitOptionsSha256), fitWorker: evidence.receipt, reranker: evidence.binding,
    thresholds: FUSION_THRESHOLDS, model, calibration };
  const oofRows = fitted?.oof.rows ?? examples.filter(row => row.partition === 'fit').map(row => ({
    queryId: row.queryId, familyId: row.familyId, fold: null, status: 'INCOMPLETE', answerable: row.relevantMemoryIds.length > 0,
    candidateCount: preparation.plan.queries.find(q => q.queryId === row.queryId)!.candidates.length,
    missingRelevantCandidate: null, top: null, gap: 0, ordered: [], correct: false }));
  return { artifact, status: !input.complete || model === null ? 'partial' as const : 'complete' as const,
    oofResults: oofRows.map(row => ({ queryId: row.queryId, ranked: row.ordered.slice(0, 10).map(hit => hit.memoryId), abstain: row.ordered.length === 0 })),
    oofDiagnostics: oofRows,
    report: { ablation, scoreDomain: 'LINEAR_LOGIT', training: fitted?.report ?? { status: 'INCOMPLETE', optimizerSteps: 0 },
      oof: fitted === null ? { status: 'INCOMPLETE', folds: [] } : { status: fitted.oof.status, folds: fitted.oof.folds },
      queries: examples.length, fitQueries: examples.length - calibrationExamples.length, calibrationQueries: calibrationExamples.length,
      calibrationAnswerable: calibrationExamples.filter(row => row.relevantMemoryIds.length).length,
      correctCalibrationTopWithoutRejection: model === null ? null : observations.filter(row => row.correct).length,
      missingRaw: input.missingRaw, missingContext: input.missingContext,
      shortlist: { answerable: examples.filter(row => row.relevantMemoryIds.length).length,
        withAnyRelevantCandidate: preparation.plan.queries.filter(row => row.candidates.some(candidate =>
          examples.find(example => example.queryId === row.queryId)!.relevantMemoryIds.includes(candidate.memoryId))).length },
      interpretation: 'DEVELOPER_CALIBRATION_USED_FOR_DESIGN_NOT_INDEPENDENT_HOLDOUT; UNION_OF_GOLD_GROUPS_TARGET; ORIGINAL_SCORER_RETAINS_EVERY_GROUP',
      ablationMeaning: { NO_TIME: 'REMOVES_EXPLICIT_METADATA_TIME_BLOCK; CACHED_CONTEXT_AND_QUERY_CUES_RETAINED',
        NO_RETRIEVAL: 'REMOVES_LEARNED_DENSE_LEXICAL_TERMS; ORIGINAL_SHORTLIST_AND_RRF_TIE_RETAINED' } } };
}
function checkedFusionPolicy(raw: unknown, preparation: MemoryRerankPreparation, evidence: MemoryRerankScores): MemoryRerankFusionPolicy {
  const value = fields(raw, ['format', 'binding', 'pool', 'selection', 'fusionSourceSha256', 'semanticFamilyMapSha256',
    'fitPlanSha256', 'fitInputs', 'fitBank', 'labelsSha256', 'fitOptionsSha256', 'fitWorker', 'reranker', 'thresholds', 'model', 'calibration']);
  requireValue(value.format === 'memory-rerank-fusion-policy-v1' && hash(value.fusionSourceSha256) === fusionSourcePin(), 'FUSION_SOURCE_BINDING');
  sameObject(value.binding, preparation.plan.binding, 'FUSION_POLICY_BINDING'); sameObject(value.pool, preparation.plan.pool, 'FUSION_POLICY_POOL');
  sameObject(value.selection, RERANK_SELECTION, 'RERANK_SELECTION'); sameObject(value.thresholds, FUSION_THRESHOLDS, 'FUSION_THRESHOLDS');
  ['semanticFamilyMapSha256', 'fitPlanSha256', 'labelsSha256', 'fitOptionsSha256'].forEach(key => hash(value[key]));
  Object.values(fields(value.fitInputs, ['memoriesSha256', 'queriesSha256'])).forEach(hash);
  Object.values(fields(value.fitBank, receiptKeys('qwen'))).forEach(hash);
  const worker = fields(value.fitWorker, ['inputSha256', 'reportSha256', 'outputSha256']);
  hash(worker.inputSha256); hash(worker.reportSha256); if (worker.outputSha256 !== null) hash(worker.outputSha256);
  requireValue(JSON.stringify(value.reranker) === JSON.stringify(evidence.binding), 'FUSION_POLICY_WORKER');
  if (value.model !== null) checkedFusionModel(value.model);
  const calibration = fields(value.calibration, ['status', 'minimumTopScore', 'minimumGap', 'counts']);
  requireValue(['QUALIFIED', 'NO_QUALIFIED_POLICY', 'INCOMPLETE', 'INSUFFICIENT_FIT', 'INSUFFICIENT_CALIBRATION'].includes(String(calibration.status)), 'FUSION_CALIBRATION');
  if (calibration.status === 'QUALIFIED') {
    requireValue(value.model !== null && typeof calibration.minimumTopScore === 'number' && Number.isFinite(calibration.minimumTopScore)
      && typeof calibration.minimumGap === 'number' && Number.isFinite(calibration.minimumGap) && calibration.minimumGap >= 0, 'FUSION_CALIBRATION');
    const counts = fields(calibration.counts, ['queries', 'answerable', 'unanswerable', 'accepted', 'correctTop', 'wrongTop',
      'rejectedUnanswerable', 'correctAnswerableCoverage', 'noAnswerRejection', 'wrongTopRate']);
    requireValue(Object.values(counts).every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)
      && (counts.correctAnswerableCoverage as number) >= FUSION_THRESHOLDS.minimumAnswerableCoverage
      && (counts.noAnswerRejection as number) >= FUSION_THRESHOLDS.minimumNoAnswerRejection
      && (counts.wrongTopRate as number) <= FUSION_THRESHOLDS.maximumWrongTopRate, 'FUSION_CALIBRATION');
  } else requireValue(calibration.minimumTopScore === null && calibration.minimumGap === null && calibration.counts === null, 'FUSION_CALIBRATION');
  return raw as MemoryRerankFusionPolicy;
}
export function rankMemoryRerankFusionV3(preparedInput: PreparedRetrieval, bank: RetrievalV3Bank, preparedSha256: string,
  evidence: MemoryRerankScores, rawPolicy: unknown) {
  const prepared = checkedPrepared(preparedInput), preparation = prepareMemoryRerank(prepared, bank, preparedSha256);
  const policy = checkedFusionPolicy(rawPolicy, preparation, evidence), input = fusionInput(prepared, preparation, evidence);
  const available = input.complete && policy.model !== null, results: RetrievalResult[] = [], calibratedResults: RetrievalResult[] = [];
  const diagnostics = input.queries.map((query, i) => {
    const rank = available ? rankFusionQuery(query, policy.model!) : { queryId: query.queryId, top: null, gap: 0, ordered: [] };
    const ordered = rank.ordered.slice(0, 10), original = preparation.plan.queries[i]!;
    const accepted = available && policy.calibration.status === 'QUALIFIED' && rank.top !== null
      && rank.top >= policy.calibration.minimumTopScore! && rank.gap >= policy.calibration.minimumGap!;
    results.push({ queryId: query.queryId, ranked: ordered.map(row => row.memoryId), abstain: ordered.length === 0 });
    calibratedResults.push({ queryId: query.queryId,
      ranked: accepted ? ordered.filter(row => row.score >= policy.calibration.minimumTopScore!).map(row => row.memoryId) : [], abstain: !accepted });
    return { ...rank, ordered, candidateCount: original.candidates.length, eligibleCount: original.eligibleCount, complete: available,
      rejection: !input.complete ? 'INCOMPLETE' : policy.model === null ? 'INSUFFICIENT_FIT' : ordered.length === 0 ? 'EMPTY_CANDIDATES'
        : accepted ? null : policy.calibration.status === 'QUALIFIED' ? 'BELOW_THRESHOLD' : policy.calibration.status };
  });
  return { status: available ? 'complete' as const : 'partial' as const, calibration: input.complete ? policy.calibration.status : 'INCOMPLETE',
    results, calibratedResults, diagnostics };
}

const canonical = (path: string) => process.platform === 'win32' ? resolve(path).toLowerCase() : resolve(path);
function pathFor(value: string, directory = false, runtime = true): string {
  requireValue(isAbsolute(value), 'ABSOLUTE_PATH'); const path = resolve(value);
  requireValue(canonical(realpathSync(path)) === canonical(path), 'LINK_PATH');
  requireValue(directory ? statSync(path).isDirectory() : statSync(path).isFile(), 'PATH_KIND');
  if (runtime) {
    const withinSource = relative(dirname(dirname(fileURLToPath(import.meta.url))), path);
    requireValue(withinSource !== '' && (withinSource.startsWith('..' + sep) || isAbsolute(withinSource)), 'SOURCE_RUNTIME');
    requireValue(!path.split(/[\\/]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ONEDRIVE_RUNTIME');
    requireValue(process.platform !== 'win32' || /^D:[\\/]/iu.test(path), 'RUNTIME_DRIVE');
  }
  return path;
}
function read(path: string, maximum = 16 * 1024 * 1024, runtime = true): Buffer {
  const actual = pathFor(path, false, runtime); requireValue(statSync(actual).size <= maximum, 'FILE_SIZE');
  const data = readFileSync(actual); requireValue(data.length <= maximum, 'FILE_SIZE'); return data;
}
function json(data: Buffer): unknown {
  const text = data.toString('utf8'); requireValue(Buffer.from(text, 'utf8').equals(data), 'UTF8');
  try { return JSON.parse(text) as unknown; } catch { throw new Error('MEMORY_V3_JSON'); }
}
function pinned(path: string, pin: string): Buffer { const data = read(path); requireValue(sha(data) === hash(pin), 'FILE_HASH'); return data; }
function pinnedRerank(path: string, pin: string): Buffer {
  const data = read(path, 128 * 1024 * 1024); requireValue(sha(data) === hash(pin), 'FILE_HASH'); return data;
}
function jsonLines(data: Buffer, maximum: number): readonly unknown[] {
  const text = data.toString('utf8'); requireValue(Buffer.from(text, 'utf8').equals(data), 'UTF8');
  const lines = text === '' ? [] : text.split('\n'); if (lines.at(-1) === '') lines.pop();
  requireValue(lines.length <= maximum && lines.every(line => line.trim().length > 0), 'RERANK_LINES');
  return lines.map(line => json(Buffer.from(line, 'utf8')));
}
function integer(value: unknown): value is number { return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0; }
function textValue(value: unknown): value is string {
  return typeof value === 'string' && !value.includes('\0') && Buffer.from(value, 'utf8').toString('utf8') === value;
}
function wireDate(value: unknown, nullable: boolean): boolean {
  if (value === null) return nullable;
  if (typeof value !== 'string') return false;
  if (/^\d{4}-\d{2}-\d{2}$/u.test(value)) {
    const date = Date.parse(value + 'T00:00:00.000Z');
    return Number.isFinite(date) && new Date(date).toISOString().slice(0, 10) === value;
  }
  const parts = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,3}))?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$/u.exec(value);
  if (parts === null) return false;
  // Check the local calendar before applying the offset; retain the original bytes for pair binding.
  const local = parts[1] + '.' + (parts[2] ?? '').padEnd(3, '0') + 'Z', date = Date.parse(local);
  return Number.isFinite(Date.parse(value)) && Number.isFinite(date) && new Date(date).toISOString() === local;
}
function checkedPair(raw: unknown): MemoryRerankPair {
  const p = fields(raw, ['pairId', 'queryId', 'memoryId', 'revision', 'queryText', 'asOf', 'statement', 'kind', 'createdAt', 'validFrom', 'validTo']);
  const queryId = identifier(p.queryId), memoryId = identifier(p.memoryId);
  requireValue(hash(p.pairId) === pairIdFor(queryId, memoryId) && p.revision === 1
    && textValue(p.queryText) && p.queryText.trim().length > 0 && textValue(p.statement)
    && ['episode', 'fact', 'preference', 'plan', 'inference', 'self'].includes(String(p.kind))
    && wireDate(p.asOf, false) && wireDate(p.createdAt, false) && wireDate(p.validFrom, true) && wireDate(p.validTo, true), 'RERANK_PAIR');
  // Re-establish the frozen key order before comparing a shared full/native pair.
  return { pairId: p.pairId as string, queryId, memoryId, revision: 1, queryText: p.queryText as string,
    asOf: p.asOf as string, statement: p.statement as string, kind: p.kind as PublicMemory['kind'], createdAt: p.createdAt as string,
    validFrom: p.validFrom as string | null, validTo: p.validTo as string | null };
}
export function loadMemoryRerankScores(preparation: MemoryRerankPreparation, args: Readonly<{
  inputPath: string; inputSha256: string; outputDirectory: string; reportSha256: string; workerSha256: string;
  modelManifestPath: string; modelManifestSha256: string;
}>): MemoryRerankScores {
  const input = pinnedRerank(args.inputPath, args.inputSha256), pairs = jsonLines(input, 13192).map(checkedPair);
  const byPair = new Map(pairs.map(pair => [pair.pairId, pair])); requireValue(byPair.size === pairs.length, 'RERANK_DUPLICATE_PAIR');
  requireValue(preparation.pairs.every(pair => JSON.stringify(byPair.get(pair.pairId)) === JSON.stringify(pair)), 'RERANK_PAIR_COVERAGE');
  const manifest = fields(json(pinned(args.modelManifestPath, args.modelManifestSha256)), ['format', 'modelId', 'revision', 'files']);
  requireValue(manifest.format === 'memory-bge-reranker-artifacts-v1' && manifest.modelId === MEMORY_RERANK_MODEL.modelId
    && manifest.revision === MEMORY_RERANK_MODEL.revision, 'RERANK_MODEL');
  const modelFiles = rows(manifest.files, 5).map(value => {
    const file = fields(value, ['path', 'bytes', 'sha256']); hash(file.sha256);
    requireValue(typeof file.path === 'string' && ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors'].includes(file.path)
      && integer(file.bytes) && file.bytes > 0, 'RERANK_MODEL_FILE'); return file;
  });
  requireValue(modelFiles.length === 5 && new Set(modelFiles.map(file => file.path)).size === 5, 'RERANK_MODEL_FILES');
  const directory = pathFor(args.outputDirectory, true), reportData = pinnedRerank(join(directory, 'report.json'), args.reportSha256);
  const report = fields(json(reportData), ['format', 'status', 'error', 'workerSha256', 'template', 'recipe', 'model', 'input', 'output', 'execution', 'tokenization']);
  requireValue(report.format === 'memory-bge-reranker-report-v1' && ['complete', 'partial', 'failed'].includes(String(report.status))
    && (report.error === null || typeof report.error === 'string') && report.workerSha256 === hash(args.workerSha256), 'RERANK_REPORT');
  sameObject(report.template, MEMORY_RERANK_TEMPLATE, 'RERANK_TEMPLATE'); sameObject(report.recipe, MEMORY_RERANK_RECIPE, 'RERANK_RECIPE');
  const model = report.model === null ? null : fields(report.model, ['modelId', 'revision', 'manifestSha256', 'files']);
  const reportedFiles = model?.files === null || model === null ? [] : rows(model.files, 5).map(value => fields(value, ['path', 'bytes', 'sha256']));
  const modelBound = model !== null && model.modelId === MEMORY_RERANK_MODEL.modelId && model.revision === MEMORY_RERANK_MODEL.revision
    && model.manifestSha256 === args.modelManifestSha256 && reportedFiles.length === 5
    && new Set(reportedFiles.map(file => file.path)).size === 5 && modelFiles.every(file => reportedFiles.some(observed =>
      observed.path === file.path && observed.bytes === file.bytes && observed.sha256 === file.sha256));
  if (model !== null) for (const [key, expected] of Object.entries({ ...MEMORY_RERANK_MODEL, manifestSha256: args.modelManifestSha256 }))
    requireValue(model[key] === null || model[key] === expected, 'RERANK_MODEL_BINDING');
  const observedInput = fields(report.input, ['sha256', 'bytes', 'pairs']);
  for (const [key, expected] of Object.entries({ sha256: args.inputSha256, bytes: input.length, pairs: pairs.length }))
    requireValue(observedInput[key] === null || observedInput[key] === expected, 'RERANK_INPUT');
  const inputBound = observedInput.sha256 === args.inputSha256 && observedInput.bytes === input.length && observedInput.pairs === pairs.length;
  const output = fields(report.output, ['sha256', 'bytes', 'rows']), outputPath = join(directory, 'scores.jsonl');
  let scoreRows: readonly unknown[] = [], outputSha256: string | null = null;
  if (output.sha256 === null) requireValue(output.bytes === null && output.rows === null && !existsSync(outputPath), 'RERANK_OUTPUT');
  else {
    const data = pinnedRerank(outputPath, hash(output.sha256)); scoreRows = jsonLines(data, pairs.length * 2); outputSha256 = hash(output.sha256);
    requireValue(output.bytes === data.length && output.rows === scoreRows.length, 'RERANK_OUTPUT');
  }
  if (scoreRows.length) requireValue(modelBound && inputBound, 'RERANK_SCORED_BINDING');
  const scores: Record<PairArm, Map<string, number>> = { raw: new Map(), context: new Map() };
  const ordinals = new Map(pairs.map((pair, i) => [pair.pairId, i])); let previous = -1;
  for (const raw of scoreRows) {
    const score = fields(raw, ['pairId', 'arm', 'score']); requireValue(score.arm === 'raw' || score.arm === 'context', 'RERANK_SCORE_ARM');
    const id = hash(score.pairId), ordinal = ordinals.get(id);
    requireValue(ordinal !== undefined && typeof score.score === 'number' && Number.isFinite(score.score)
      && Math.fround(score.score) === score.score, 'RERANK_SCORE');
    const position = ordinal + (score.arm === 'context' ? pairs.length : 0);
    requireValue(position > previous, 'RERANK_SCORE_ORDER'); previous = position; scores[score.arm].set(id, score.score);
  }
  const tokenRows = rows(report.tokenization, pairs.length * 2);
  requireValue(tokenRows.length === pairs.length * 2, 'RERANK_TOKEN_COVERAGE');
  const windows: Record<PairArm, Map<string, WindowObservation>> = { raw: new Map(), context: new Map() };
  const windowDetails = new Map<string, Record<string, unknown>>();
  const numericKeys = ['bodyBytes', 'queryTokensOriginal', 'bodyTokensOriginal', 'bodyTokensUsed', 'bodyWindowEndCodePoints', 'bodyWindowBytes',
    'queryTokens', 'documentTokens', 'pairTokens', 'paddingTokens', 'queryMetadataTokens', 'documentMetadataTokens'];
  for (let i = 0; i < tokenRows.length; i++) {
    const pair = pairs[i % pairs.length]!, arm: PairArm = i < pairs.length ? 'raw' : 'context';
    const token = fields(tokenRows[i], ['pairId', 'queryId', 'memoryId', 'revision', 'arm', 'status', 'reason', 'bodyStatus', 'bodySha256',
      'bodyWindowSha256', 'bodyTruncated', ...numericKeys]);
    requireValue(token.pairId === pair.pairId && token.queryId === pair.queryId && token.memoryId === pair.memoryId && token.revision === 1
      && token.arm === arm && ['scored', 'rejected', 'failed', 'not_run'].includes(String(token.status))
      && (token.reason === null || typeof token.reason === 'string') && ['present', 'empty', 'missing'].includes(String(token.bodyStatus)), 'RERANK_TOKEN_IDENTITY');
    numericKeys.forEach(key => requireValue(token[key] === null || integer(token[key]), 'RERANK_TOKEN_NUMBER'));
    for (const key of ['bodySha256', 'bodyWindowSha256']) if (token[key] !== null) hash(token[key]);
    requireValue(token.bodyTruncated === null || typeof token.bodyTruncated === 'boolean', 'RERANK_TRUNCATION');
    if (token.bodyStatus !== 'missing') requireValue(token.bodyStatus === (pair.statement === '' ? 'empty' : 'present')
      && token.bodyBytes === Buffer.byteLength(pair.statement) && token.bodySha256 === sha(pair.statement), 'RERANK_BODY');
    else requireValue(token.bodyBytes === null && token.bodySha256 === null, 'RERANK_BODY');
    if (token.bodyWindowEndCodePoints !== null) {
      const points = Array.from(pair.statement), end = token.bodyWindowEndCodePoints as number;
      requireValue(end <= points.length, 'RERANK_WINDOW'); const window = points.slice(0, end).join('');
      requireValue(token.bodyWindowBytes === Buffer.byteLength(window) && token.bodyWindowSha256 === sha(window), 'RERANK_WINDOW');
      if (token.bodyTruncated === false) requireValue(end === points.length && token.bodyTokensUsed === token.bodyTokensOriginal, 'RERANK_FULL_WINDOW');
    } else requireValue(token.bodyWindowBytes === null && token.bodyWindowSha256 === null, 'RERANK_WINDOW');
    requireValue((token.status === 'scored') === scores[arm].has(pair.pairId), 'RERANK_TOKEN_SCORE');
    if (token.status === 'scored') {
      requireValue(numericKeys.every(key => integer(token[key])) && token.reason === null && token.bodyStatus !== 'missing'
        && token.bodySha256 !== null && token.bodyWindowSha256 !== null && typeof token.bodyTruncated === 'boolean', 'RERANK_SCORED_TOKEN');
      const n = token as Record<string, number>;
      // A truncated prefix is re-tokenized. Its token count is not min(original, 384).
      requireValue(n.queryTokensOriginal! <= 384 && n.bodyTokensUsed! <= 384
        && n.queryTokens! <= (arm === 'raw' ? 384 : 464) && n.documentTokens! <= (arm === 'raw' ? 384 : 556)
        && n.pairTokens === n.queryTokens! + n.documentTokens! + 4 && n.pairTokens! <= 1024
        && n.paddingTokens === 1024 - n.pairTokens!, 'RERANK_TOKEN_BUDGET');
      if (arm === 'raw') requireValue(n.queryTokens === n.queryTokensOriginal && n.documentTokens === n.bodyTokensUsed
        && n.queryMetadataTokens === 0 && n.documentMetadataTokens === 0, 'RERANK_RAW_TOKENS');
      if (token.bodyTruncated) requireValue(n.bodyWindowEndCodePoints! < Array.from(pair.statement).length, 'RERANK_TRUNCATION');
    }
    const previousWindow = windowDetails.get(pair.pairId);
    if (previousWindow) for (const key of ['bodyWindowEndCodePoints', 'bodyWindowBytes', 'bodyWindowSha256', 'bodyTokensUsed', 'bodyTruncated'])
      requireValue(token[key] === null || previousWindow[key] === null || token[key] === previousWindow[key], 'RERANK_SHARED_WINDOW');
    else windowDetails.set(pair.pairId, token);
    windows[arm].set(pair.pairId, { bodyTruncated: token.bodyTruncated as boolean | null, bodyWindowSha256: token.bodyWindowSha256 as string | null });
  }
  const execution = fields(report.execution, ['forwardCalls', 'batchSizes', 'elapsedSeconds', 'peakAllocatedBytes', 'peakReservedBytes']);
  const batches = rows(execution.batchSizes, pairs.length * 2);
  requireValue(integer(execution.forwardCalls) && execution.forwardCalls === batches.length && batches.every(n => n === 1 || n === 2)
    && (execution.elapsedSeconds === null || (typeof execution.elapsedSeconds === 'number' && Number.isFinite(execution.elapsedSeconds)
      && execution.elapsedSeconds >= 0)), 'RERANK_EXECUTION');
  const dispatched = batches.reduce<number>((sum, n) => sum + (n as number), 0);
  requireValue(dispatched >= scoreRows.length && dispatched <= pairs.length * 2, 'RERANK_DISPATCH');
  for (const key of ['peakAllocatedBytes', 'peakReservedBytes']) requireValue(execution[key] === null
    || (integer(execution[key]) && execution[key] <= MEMORY_RERANK_RECIPE.allocatorLimitBytes), 'RERANK_PEAK');
  if (report.status === 'complete') requireValue(report.error === null && modelBound && inputBound && outputSha256 !== null
    && execution.elapsedSeconds !== null && scoreRows.length === pairs.length * 2 && dispatched === pairs.length * 2
    && (!pairs.length || (integer(execution.peakAllocatedBytes) && execution.peakAllocatedBytes > 0
      && integer(execution.peakReservedBytes) && execution.peakReservedBytes >= execution.peakAllocatedBytes)), 'RERANK_COMPLETE');
  return { binding: { workerSha256: hash(args.workerSha256), modelManifestSha256: hash(args.modelManifestSha256), model: MEMORY_RERANK_MODEL,
    template: MEMORY_RERANK_TEMPLATE, recipe: MEMORY_RERANK_RECIPE }, reportStatus: report.status as MemoryRerankScores['reportStatus'],
    receipt: { inputSha256: hash(args.inputSha256), reportSha256: hash(args.reportSha256), outputSha256 }, scores, windows };
}
function sourcePins() {
  return { consumerSha256: sha(read(fileURLToPath(import.meta.url), 1024 * 1024, false)),
    rankerSha256: sha(read(fileURLToPath(new URL('../src/memory-hybrid-retrieval.ts', import.meta.url)), 1024 * 1024, false)),
    legacyConsumerSha256: sha(read(fileURLToPath(new URL('./memory-retrieval-eval.ts', import.meta.url)), 1024 * 1024, false)) };
}
function qwenLoaderPin(): string {
  return sha(read(fileURLToPath(new URL('./memory-qwen-vector-bank.ts', import.meta.url)), 1024 * 1024, false));
}
export function loadMemoryRetrievalV3Prepared(directory: string, preparedSha256: string): PreparedRetrieval {
  const path = pathFor(directory, true), data = pinned(join(path, 'prepared.json'), preparedSha256);
  const result = json(read(join(path, 'result.json'))) as Record<string, unknown> | null;
  const index = json(read(join(path, 'INDEX.json'))) as Record<string, unknown> | null;
  requireValue(result?.status === 'complete' && result.phase === 'prepare' && result.files !== null && typeof result.files === 'object'
    && (result.files as Record<string, unknown>)['prepared.json'] === preparedSha256
    && index?.format === 'memory-retrieval-eval-index-v1' && index.phase === 'prepare'
    && index.sourceSha256 === sourcePins().legacyConsumerSha256, 'PREPARE_RECEIPT');
  return checkedPrepared(json(data));
}
export function loadMemoryRetrievalV3Bank(prepared: PreparedRetrieval, selectedEncoder: RetrievalV3Encoder,
  manifestPath: string, manifestSha256: string): RetrievalV3Bank {
  encoder(selectedEncoder);
  if (selectedEncoder === 'qwen') {
    const bank = loadQwenRetrievalVectorBank(prepared, manifestPath, manifestSha256);
    // The loader checks the complete contract. Re-read the same pinned bytes only for provenance.
    const manifest = json(pinned(manifestPath, manifestSha256)) as Record<string, unknown>;
    const report = json(pinned(join(string(manifest.runDirectory), 'report.json'), hash(manifest.reportSha256))) as Record<string, unknown>;
    const output = report.output as Record<string, unknown>;
    return { binding: { ...QWEN, modelManifestSha256: bank.modelManifestSha256, workerSha256: bank.workerSha256,
      ...sourcePins(), qwenVectorBankLoaderSha256: qwenLoaderPin() },
    receipt: { manifestSha256: hash(manifestSha256), inputSha256: hash(manifest.inputSha256), outputSha256: hash(output.sha256),
      indexSha256: hash(manifest.indexSha256), reportSha256: hash(manifest.reportSha256),
      launcherIndexSha256: hash(manifest.launcherIndexSha256), launcherResultSha256: hash(manifest.launcherResultSha256) }, vectors: bank.vectors };
  }
  const manifest = json(pinned(manifestPath, manifestSha256)) as Record<string, unknown>;
  const report = json(pinned(join(string(manifest.runDirectory), 'report.json'), hash(manifest.reportSha256))) as Record<string, unknown>;
  const bank = loadRetrievalVectorBank(prepared, manifestPath, manifestSha256);
  // The original loader validates these objects and verifies the original actual output bytes.
  const output = report.output as Record<string, unknown>;
  return { binding: { ...E5, modelManifestSha256: bank.modelManifestSha256, workerSha256: bank.workerSha256, ...sourcePins() },
    receipt: { manifestSha256: hash(manifestSha256), inputSha256: hash(manifest.inputSha256), outputSha256: hash(output.sha256),
      indexSha256: hash(manifest.indexSha256), reportSha256: hash(manifest.reportSha256) }, vectors: bank.vectors };
}
const writeJson = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx' });
const writeRows = (path: string, value: readonly unknown[]) => writeFileSync(path, value.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
function argumentsFor(argv: readonly string[]) {
  const phase = argv[0]; requireValue(phase === 'fit' || phase === 'rank'
    || phase === 'prepare-rerank' || phase === 'calibrate-rerank' || phase === 'rank-rerank'
    || phase === 'fit-rerank-fusion' || phase === 'rank-rerank-fusion', 'PHASE');
  const values = new Map<string, string>();
  for (let i = 1; i < argv.length; i += 2) {
    const key = argv[i]!, value = argv[i + 1];
    requireValue(key.startsWith('--') && value !== undefined && !value.startsWith('--') && !values.has(key.slice(2)), 'ARGUMENTS');
    values.set(key.slice(2), value);
  }
  const common = ['encoder', 'prepared', 'prepared-sha256', 'vectors-manifest', 'vectors-manifest-sha256', 'output-dir'];
  const development = ['labels', 'labels-sha256', 'fit-options', 'fit-options-sha256'];
  const worker = ['worker-input', 'worker-input-sha256', 'worker-output', 'worker-report-sha256', 'reranker-worker-sha256', 'model-manifest', 'model-manifest-sha256'];
  const required = phase === 'fit-rerank-fusion' ? [...common, 'plan', 'plan-sha256', ...worker, ...development, 'ablation']
    : phase === 'rank-rerank-fusion' ? [...common, 'plan', 'plan-sha256', ...worker, 'policy', 'policy-sha256']
    : phase === 'fit' ? [...common, ...development] : phase === 'rank' ? [...common, 'mode']
    : phase === 'prepare-rerank' ? common : [...common, 'plan', 'plan-sha256', ...(phase === 'calibrate-rerank' ? development : ['arm'])];
  const optional = [...(phase === 'rank' || phase === 'rank-rerank' ? ['policy', 'policy-sha256'] : []),
    ...(phase === 'calibrate-rerank' || phase === 'rank-rerank' ? worker : [])];
  requireValue(required.every(key => values.has(key)) && [...values.keys()].every(key => required.includes(key) || optional.includes(key))
    && values.has('policy') === values.has('policy-sha256') && (worker.every(key => !values.has(key)) || worker.every(key => values.has(key))), 'ARGUMENTS');
  return { phase, get: (key: string) => values.get(key)!, has: (key: string) => values.has(key) };
}
export function runMemoryRetrievalV3(argv: readonly string[]): number {
  let output: string | undefined;
  try {
    const args = argumentsFor(argv), requested = args.get('output-dir'); requireValue(isAbsolute(requested), 'ABSOLUTE_PATH');
    pathFor(dirname(requested), true); requireValue(!existsSync(requested), 'OUTPUT_EXISTS');
    const temps = ['TEMP', 'TMP', 'TMPDIR'].map(key => pathFor(process.env[key] ?? '', true));
    requireValue(temps.every(value => canonical(value) === canonical(temps[0]!)), 'TEMP_BINDING');
    mkdirSync(requested); output = resolve(requested);
    writeJson(join(output, 'INDEX.json'), { format: 'memory-retrieval-v3-run-index-v1', phase: args.phase, encoder: args.get('encoder'),
      source: { ...sourcePins(), ...(args.get('encoder') === 'qwen' ? { qwenVectorBankLoaderSha256: qwenLoaderPin() } : {}),
        ...(args.phase.endsWith('-fusion') ? { fusionSourceSha256: fusionSourcePin() } : {}) },
      startedAt: new Date().toISOString(), scope: 'OFFLINE_DEVELOPMENT_NO_MODEL_EXECUTION_OR_SEALED_ACCEPTANCE', completion: 'result.json' });
    const selectedEncoder = encoder(args.get('encoder'));
    const prepared = loadMemoryRetrievalV3Prepared(args.get('prepared'), args.get('prepared-sha256'));
    const bank = loadMemoryRetrievalV3Bank(prepared, selectedEncoder, args.get('vectors-manifest'), args.get('vectors-manifest-sha256'));
    const inputs = { preparedSha256: hash(args.get('prepared-sha256')), vectorsManifestSha256: hash(args.get('vectors-manifest-sha256')) };
    let report: Record<string, unknown>, names: string[], completion: 'complete' | 'partial' = 'complete';
    if (args.phase === 'fit') {
      const fitted = fitMemoryRetrievalV3(prepared, bank, json(pinned(args.get('labels'), args.get('labels-sha256'))),
        json(pinned(args.get('fit-options'), args.get('fit-options-sha256'))));
      writeJson(join(output, 'policy.json'), fitted.artifact);
      report = { qualification: fitted.status, fit: fitted.report, inputs: { ...inputs, labelsSha256: hash(args.get('labels-sha256')),
        fitOptionsSha256: hash(args.get('fit-options-sha256')) } }; names = ['policy.json'];
    } else if (args.phase === 'rank') {
      const policy = args.has('policy') ? json(pinned(args.get('policy'), args.get('policy-sha256'))) : undefined;
      const result = rankMemoryRetrievalV3(prepared, bank, args.get('mode') as MemoryHybridMode, policy);
      writeRows(join(output, 'results.jsonl'), result.results); writeRows(join(output, 'diagnostics.jsonl'), result.diagnostics);
      report = { mode: args.get('mode'), calibration: result.calibration, queries: prepared.queries.length, resultRows: result.results.length,
        abstained: result.results.filter(row => row.abstain).length,
        inputs: { ...inputs, policySha256: args.has('policy') ? hash(args.get('policy-sha256')) : null } };
      names = ['results.jsonl', 'diagnostics.jsonl'];
    } else {
      const preparation = prepareMemoryRerank(prepared, bank, inputs.preparedSha256);
      if (args.phase === 'prepare-rerank') {
        writeJson(join(output, 'plan.json'), preparation.plan); writeFileSync(join(output, 'pairs.jsonl'), rowBytes(preparation.pairs), { flag: 'wx' });
        report = { queries: preparation.plan.queries.length, pairs: preparation.pairs.length,
          emptyQueries: preparation.plan.queries.filter(row => !row.candidates.length).length, inputs, selection: RERANK_SELECTION };
        names = ['plan.json', 'pairs.jsonl'];
      } else {
        const frozenPlan = json(pinnedRerank(args.get('plan'), args.get('plan-sha256')));
        requireValue(JSON.stringify(frozenPlan) === JSON.stringify(preparation.plan), 'RERANK_PLAN_BINDING');
        const evidence = args.has('worker-input') ? loadMemoryRerankScores(preparation, { inputPath: args.get('worker-input'), inputSha256: args.get('worker-input-sha256'),
          outputDirectory: args.get('worker-output'), reportSha256: args.get('worker-report-sha256'), workerSha256: args.get('reranker-worker-sha256'),
          modelManifestPath: args.get('model-manifest'), modelManifestSha256: args.get('model-manifest-sha256') }) : undefined;
        const rerankInputs = { ...inputs, planSha256: hash(args.get('plan-sha256')), worker: evidence?.receipt ?? null };
        if (args.phase === 'fit-rerank-fusion') {
          const fitted = fitMemoryRerankFusionV3(prepared, bank, inputs.preparedSha256,
            json(pinned(args.get('labels'), args.get('labels-sha256'))), json(pinned(args.get('fit-options'), args.get('fit-options-sha256'))),
            evidence!, args.get('ablation') as FusionAblation, { labelsSha256: args.get('labels-sha256'), fitOptionsSha256: args.get('fit-options-sha256') });
          writeJson(join(output, 'policy.json'), fitted.artifact); writeRows(join(output, 'oof-results.jsonl'), fitted.oofResults);
          writeRows(join(output, 'oof-diagnostics.jsonl'), fitted.oofDiagnostics); names = ['policy.json', 'oof-results.jsonl', 'oof-diagnostics.jsonl'];
          completion = fitted.status; report = { qualification: fitted.artifact.calibration.status, fit: fitted.report,
            inputs: { ...rerankInputs, labelsSha256: fitted.artifact.labelsSha256, fitOptionsSha256: fitted.artifact.fitOptionsSha256 } };
        } else if (args.phase === 'rank-rerank-fusion') {
          const result = rankMemoryRerankFusionV3(prepared, bank, inputs.preparedSha256, evidence!, json(pinned(args.get('policy'), args.get('policy-sha256'))));
          writeRows(join(output, 'results.jsonl'), result.results); writeRows(join(output, 'diagnostics.jsonl'), result.diagnostics);
          writeRows(join(output, 'calibrated-results.jsonl'), result.calibratedResults);
          names = ['results.jsonl', 'diagnostics.jsonl', 'calibrated-results.jsonl']; completion = result.status;
          report = { calibration: result.calibration, queries: prepared.queries.length, resultRows: result.results.length,
            resultsRole: 'PRE_REJECTION_RANKING_NOT_QUALIFICATION', calibratedResults: 'calibrated-results.jsonl',
            workerStatus: evidence!.reportStatus, inputs: { ...rerankInputs, policySha256: hash(args.get('policy-sha256')) } };
        } else if (args.phase === 'calibrate-rerank') {
          const calibrated = calibrateMemoryRerank(prepared, bank, inputs.preparedSha256, json(pinned(args.get('labels'), args.get('labels-sha256'))),
            json(pinned(args.get('fit-options'), args.get('fit-options-sha256'))), evidence);
          writeJson(join(output, 'policy.json'), calibrated.artifact); names = ['policy.json'];
          if (RERANK_ARMS.some(arm => calibrated.artifact.calibration[arm].status === 'INCOMPLETE')) completion = 'partial';
          report = { qualification: Object.fromEntries(RERANK_ARMS.map(arm => [arm, calibrated.artifact.calibration[arm].status])), calibration: calibrated.report,
            inputs: { ...rerankInputs, labelsSha256: hash(args.get('labels-sha256')), fitOptionsSha256: hash(args.get('fit-options-sha256')) } };
        } else {
          const policy = args.has('policy') ? json(pinned(args.get('policy'), args.get('policy-sha256'))) : undefined;
          const result = rankMemoryRerank(preparation, args.get('arm') as MemoryRerankArm, evidence, policy);
          writeRows(join(output, 'results.jsonl'), result.results); writeRows(join(output, 'diagnostics.jsonl'), result.diagnostics);
          names = ['results.jsonl', 'diagnostics.jsonl'];
          if (policy !== undefined) { writeRows(join(output, 'calibrated-results.jsonl'), result.calibratedResults); names.push('calibrated-results.jsonl'); }
          if (result.status === 'INCOMPLETE') completion = 'partial';
          report = { arm: args.get('arm'), calibration: result.calibration, queries: prepared.queries.length, resultRows: result.results.length,
            resultsRole: 'PRE_REJECTION_RANKING_NOT_QUALIFICATION', calibratedResults: policy === undefined ? null : 'calibrated-results.jsonl',
            workerStatus: evidence?.reportStatus ?? null, inputs: { ...rerankInputs, policySha256: args.has('policy') ? hash(args.get('policy-sha256')) : null } };
        }
      }
    }
    const files = Object.fromEntries(names.map(name => [name, sha(read(join(output!, name), 128 * 1024 * 1024))]));
    writeJson(join(output, 'result.json'), { status: completion, phase: args.phase, encoder: selectedEncoder, pool: prepared.pool,
      binding: bank.binding, bank: bank.receipt, conceptAndMultimodal: 'NOT_ENABLED_UNKNOWN_FEATURES', ...report, files });
    process.stdout.write(JSON.stringify({ status: completion, phase: args.phase, encoder: selectedEncoder }) + '\n'); return completion === 'complete' ? 0 : 2;
  } catch (error) {
    const code = error instanceof Error && /^MEMORY_(?:V3|EVAL|HYBRID|QWEN_BANK|FUSION)_[A-Z0-9_]+$/u.test(error.message) ? error.message : 'MEMORY_V3_FAILED';
    if (output !== undefined) try { writeJson(join(output, 'result.json'), { status: 'failed', code }); } catch { /* Retain existing evidence. */ }
    process.stderr.write(JSON.stringify({ status: 'failed', code }) + '\n'); return 1;
  }
}
if (process.argv[1] !== undefined && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  process.exitCode = runMemoryRetrievalV3(process.argv.slice(2));
