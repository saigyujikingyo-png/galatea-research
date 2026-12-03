/** Finite fact/concept capture and frozen derivation. Owner consumption is external; no resume or global dedup. */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync,
  realpathSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { hostname } from 'node:os';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';
import type { RawTextRequestObservation } from '../src/native-seven-observation-types.ts';
import type { TokenizerConfig } from './cognitive-eval.ts';
import type { LocalMemoryEmbeddingConfig, LocalMemoryEmbeddingRequest, LocalMemoryEmbeddingResult } from '../src/local-memory-embedding.ts';
import { calibrateFactConcepts, createMemoryFactConceptIndex, encodeMemoryFactPassages,
  memoryFactPassages, startMemoryFactExtraction } from '../src/memory-fact-concepts.ts';
import type { BoundDevPassage, FactConceptDevSample, FactEncodingResult, FactExtractionAttempt,
  FactExtractionResult, FactExtractionRow, FactMemory, FactSpan, FactTokenizer } from '../src/memory-fact-concepts.ts';
import { capturePassageVector, fitEntityPairScorer, FACT_EMBEDDING } from '../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityTrainingPair, PassageVector, VectorMode } from '../src/memory-entity-resolution.ts';
import { canonical } from '../src/wf1-json.ts';

const ROOT = resolve(fileURLToPath(new URL('../', import.meta.url)));
const QUALIFICATION = 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION' as const;
const SYNTHETIC = 'SYNTHETIC_TEST_ONLY' as const;
export const CONCEPT_EVAL_BUDGET = Object.freeze({ batch: 4, passagesPerBatch: 32, candidatesPerEncode: 4,
  inputTokens: 8192, outputTokens: 4096, requestBytes: 131072, responseBytes: 65536, finalBytes: 16384,
  tokenizerTimeoutMs: 15000, extractionTimeoutMs: 600000, encodingTimeoutMs: 600000,
  settlementObservationMs: 30000, forgetHalfLifeMs: 31536000000 });
export type ConceptCohort = 'formal' | 'fit' | 'calibration' | 'holdout';
export type ConceptFilePin = Readonly<{ path: string; sha256: string }>;
export type ConceptRosterRow = Readonly<{ family: string | null; memory: FactMemory }>;
export type ConceptRoster = Readonly<{ cohort: ConceptCohort; rows: readonly ConceptRosterRow[] }>;
type Runtime = Readonly<{ node: string; platform: string; arch: string; hostname: string; tempDir: string }>;
type Owner = Readonly<{ ownerRunId: string; operatorId: string; qualification: typeof QUALIFICATION;
  backend: Readonly<{ host: string; runtimeId: 'vllm-0.31'; device: string; modelId: string; modelRevision: string }> }>;
type TokenizerBinding = TokenizerConfig & Readonly<{ pythonSha256: string; tokenizerSha256: string; templateSha256: string }>;
type EmbeddingBinding = Readonly<{ pythonPath: string; pythonSha256: string; workerPath: string; workerSha256: string;
  modelDir: string; manifestPath: string; manifestSha256: string; device: 'cpu';
  runtime: Readonly<Record<string, string | number | null>> }>;
export type ConceptCaptureConfig = Readonly<{ format: 'memory-concept-capture-config-v1'; owner: Owner;
  source: Readonly<{ commit: string }>; runtime: Runtime; cohort: ConceptCohort; input: ConceptFilePin; asOf: number;
  raw: RawTextHttpConfig; apiKeyEnv: 'MEMORY_CONCEPT_RAW_API_KEY' | null;
  tokenizer: TokenizerBinding; embedding: EmbeddingBinding; budget: typeof CONCEPT_EVAL_BUDGET }>;
type ConceptEntityOptions = Readonly<{ entityAlgorithm?: 'anchored-diagonal-v1'; entityMetric?: 'fitted' | 'identity-ablation' }>;
export type ConceptDeriveConfig = Readonly<{ format: 'memory-concept-derive-config-v1'; ownerRunId: string;
  source: Readonly<{ commit: string }>; runtime: Runtime; asOf: number;
  evaluation: ConceptFilePin; fit: ConceptFilePin | null; calibration: ConceptFilePin | null; targets: ConceptFilePin | null;
  namespace: string } & ConceptEntityOptions>;
function check(condition: unknown, code: string): asserts condition { if (!condition) throw new Error('CONCEPT_EVAL_' + code); }
export const conceptEvalSha256 = (value: string | Uint8Array): string => createHash('sha256').update(value).digest('hex');
function fields(value: unknown, keys: readonly string[]): Record<string, unknown> {
  check(value !== null && typeof value === 'object' && !Array.isArray(value)
    && Object.keys(value).length === keys.length && keys.every(k => Object.hasOwn(value, k)), 'FIELDS');
  return value as Record<string, unknown>;
}
function text(value: unknown, max = 4096): string {
  check(typeof value === 'string' && value.trim().length > 0 && value.length <= max
    && !value.includes('\0') && Buffer.from(value, 'utf8').toString('utf8') === value, 'TEXT'); return value;
}
function hash(value: unknown): string { const s = text(value, 64); check(/^[a-f0-9]{64}$/u.test(s), 'HASH'); return s; }
function integer(value: unknown, min = 0, max = Number.MAX_SAFE_INTEGER): number {
  check(typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= max, 'INTEGER'); return value;
}
function finiteTime(value: unknown): number { check(typeof value === 'number' && Number.isFinite(value), 'TIME'); return value; }
function absolute(value: unknown): string { const p = text(value); check(isAbsolute(p), 'ABSOLUTE'); return resolve(p); }
function pin(value: unknown): ConceptFilePin { const p = fields(value, ['path', 'sha256']); return { path: absolute(p.path), sha256: hash(p.sha256) }; }
function freeze<T>(v: T): T {
  if (v !== null && typeof v === 'object' && !Object.isFrozen(v)) { Object.values(v).forEach(freeze); Object.freeze(v); } return v;
}
function cohort(value: unknown): ConceptCohort {
  check(['formal', 'fit', 'calibration', 'holdout'].includes(String(value)), 'COHORT'); return value as ConceptCohort;
}
function source(value: unknown): { commit: string } {
  const s = fields(value, ['commit']); check(typeof s.commit === 'string' && /^[a-f0-9]{40}$/u.test(s.commit), 'SOURCE_COMMIT');
  return { commit: s.commit };
}
function runtime(value: unknown): Runtime {
  const r = fields(value, ['node', 'platform', 'arch', 'hostname', 'tempDir']);
  return { node: text(r.node, 64), platform: text(r.platform, 32), arch: text(r.arch, 32), hostname: text(r.hostname, 256), tempDir: absolute(r.tempDir) };
}
/** Strict duplicate-key rejection with ordinary finite JSON numbers (E5 vectors are floating point). */
function parse(data: Uint8Array): unknown {
  const raw = new TextDecoder('utf-8', { fatal: true }).decode(data), scopes: Set<string>[] = [];
  const value: unknown = JSON.parse(raw);
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] === '{') { check(scopes.length < 64, 'JSON_DEPTH'); scopes.push(new Set()); }
    else if (raw[i] === '}') scopes.pop();
    else if (raw[i] === '"') {
      const start = i++;
      while (i < raw.length) { if (raw[i] === '\\') { i += 2; continue; } if (raw[i] === '"') break; i++; }
      let after = i + 1; while (after < raw.length && /\s/u.test(raw[after]!)) after++;
      if (raw[after] === ':') { const k = JSON.parse(raw.slice(start, i + 1)) as string, scope = scopes.at(-1)!;
        check(!scope.has(k), 'DUPLICATE_JSON_KEY'); scope.add(k); }
    }
  }
  return value;
}
function jsonLines(data: Uint8Array): readonly unknown[] {
  const lines = new TextDecoder('utf-8', { fatal: true }).decode(data).split('\n'); if (lines.at(-1) === '') lines.pop();
  check(lines.length > 0 && lines.length <= 4096 && lines.every(s => s.trim()), 'JSONL'); return lines.map(s => parse(Buffer.from(s)));
}
function timestamp(value: unknown): number {
  const s = text(value, 64), n = Date.parse(s);
  check(/^\d{4}-\d{2}-\d{2}(?:T.*(?:Z|[+-]\d{2}:\d{2}))?$/u.test(s) && Number.isFinite(n), 'TIMESTAMP');
  if (s.length === 10) check(new Date(n).toISOString().slice(0, 10) === s, 'TIMESTAMP'); return n;
}
function factMemory(value: unknown): FactMemory {
  const m = fields(value, ['memoryId', 'revision', 'rootEventRefs', 'originalText', 'language', 'observedAt', 'validFrom', 'validTo', 'revoked']);
  check(Array.isArray(m.rootEventRefs) && m.rootEventRefs.length > 0 && m.rootEventRefs.length <= 32, 'ROOTS');
  const refs = m.rootEventRefs.map(v => { const r = fields(v, ['id', 'revision']); return { id: text(r.id, 128), revision: integer(r.revision, 1) }; });
  check(typeof m.revoked === 'boolean', 'REVOKED');
  const memory: FactMemory = { memoryId: text(m.memoryId, 128), revision: integer(m.revision, 1), rootEventRefs: refs,
    originalText: text(m.originalText, 32768), language: text(m.language, 32), observedAt: finiteTime(m.observedAt),
    validFrom: m.validFrom === null ? null : finiteTime(m.validFrom), validTo: m.validTo === null ? null : finiteTime(m.validTo), revoked: m.revoked };
  check(memory.validFrom === null || memory.validTo === null || memory.validTo > memory.validFrom, 'VALIDITY'); return memory;
}
export function decodeConceptRoster(input: readonly unknown[], kind: ConceptCohort): ConceptRoster {
  check(Array.isArray(input), 'ROSTER');
  const rows: ConceptRosterRow[] = input.map(value => {
    if (kind !== 'formal') { const r = fields(value, ['family', 'memory']); return { family: text(r.family, 128), memory: factMemory(r.memory) }; }
    const m = fields(value, ['memoryId', 'sourceEventId', 'lang', 'kind', 'basis', 'statement', 'createdAt', 'validFrom', 'validTo', 'revoked']);
    check(['zh', 'en', 'ja', 'mixed'].includes(String(m.lang))
      && ['fact', 'preference', 'plan', 'inference', 'self', 'episode'].includes(String(m.kind))
      && ['self_report', 'observation', 'inference'].includes(String(m.basis)) && typeof m.revoked === 'boolean', 'PUBLIC_MEMORY');
    return { family: null, memory: factMemory({ memoryId: m.memoryId, revision: 1,
      rootEventRefs: [{ id: text(m.sourceEventId, 128), revision: 1 }], originalText: m.statement, language: m.lang,
      observedAt: timestamp(m.createdAt), validFrom: timestamp(m.validFrom),
      validTo: m.validTo === null ? null : timestamp(m.validTo), revoked: m.revoked }) };
  });
  const families = new Set(rows.map(r => r.family)), live = rows.filter(r => !r.memory.revoked);
  check(new Set(rows.map(r => r.memory.memoryId)).size === rows.length, 'DUPLICATE_MEMORY');
  if (kind === 'formal') check(rows.length === 2093 && live.length === 2033 && families.size === 1, 'FORMAL_COVERAGE');
  else check(rows.length === (kind === 'fit' ? 288 : 144) && live.length === rows.length
    && families.size === (kind === 'fit' ? 24 : 12), 'DEV_COVERAGE');
  rows.sort((a, b) => a.memory.memoryId.localeCompare(b.memory.memoryId, 'en'));
  return freeze({ cohort: kind, rows });
}
export function decodeConceptCaptureConfig(value: unknown): ConceptCaptureConfig {
  const c = fields(value, ['format', 'owner', 'source', 'runtime', 'cohort', 'input', 'asOf', 'raw', 'apiKeyEnv', 'tokenizer', 'embedding', 'budget']);
  check(c.format === 'memory-concept-capture-config-v1', 'FORMAT');
  const o = fields(c.owner, ['ownerRunId', 'operatorId', 'qualification', 'backend']);
  const b = fields(o.backend, ['host', 'runtimeId', 'device', 'modelId', 'modelRevision']);
  check(o.qualification === QUALIFICATION && b.runtimeId === 'vllm-0.31'
    && b.modelId === STUDENT_TARGET.repo && b.modelRevision === STUDENT_TARGET.revision, 'MODEL_BINDING');
  const owner: Owner = { ownerRunId: text(o.ownerRunId, 96), operatorId: text(o.operatorId, 128), qualification: QUALIFICATION,
    backend: { host: text(b.host, 256), runtimeId: 'vllm-0.31', device: text(b.device, 128), modelId: STUDENT_TARGET.repo, modelRevision: STUDENT_TARGET.revision } };
  const r = fields(c.raw, ['endpoint', 'model', 'protocol', 'responseProfile', 'requestRecipe', 'maxRequestBytes', 'maxResponseBytes', 'maxFinalBytes', 'maxTokens']);
  const recipe = fields(r.requestRecipe, ['kind', 'thinking', 'temperature', 'topP']);
  check(r.model === 'nemotron-3.5-super' && r.protocol === 'openai-chat-completions' && r.responseProfile === 'vllm-0.31-final-v1'
    && r.maxRequestBytes === 131072 && r.maxResponseBytes === 65536 && r.maxFinalBytes === 16384 && r.maxTokens === 4096
    && recipe.kind === 'nemotron-3.5-vllm-text-v1' && recipe.thinking === 'off' && recipe.temperature === 0 && recipe.topP === 1, 'RAW_RECIPE');
  const raw = resolveRawTextHttpConfig(r as unknown as RawTextHttpConfig);
  check(new URL(raw.endpoint).hostname === owner.backend.host, 'ENDPOINT_HOST');
  check(c.apiKeyEnv === null || c.apiKeyEnv === 'MEMORY_CONCEPT_RAW_API_KEY', 'API_KEY_ENV');
  const t = fields(c.tokenizer, ['pythonPath', 'pythonSha256', 'assetRoot', 'tokenizerSha256', 'templateSha256', 'runtime']);
  const tr = fields(t.runtime, ['python', 'tokenizers', 'jinja2', 'markupsafe']);
  for (const v of Object.values(tr)) check(typeof v === 'string' && /^\d+\.\d+\.\d+$/u.test(v), 'TOKENIZER_RUNTIME');
  check(t.tokenizerSha256 === TEACHER_TOKENIZER_ASSETS.tokenizerSha256 && t.templateSha256 === TEACHER_TOKENIZER_ASSETS.templateSha256, 'TOKENIZER_ASSETS');
  const tokenizer: TokenizerBinding = { pythonPath: absolute(t.pythonPath), pythonSha256: hash(t.pythonSha256), assetRoot: absolute(t.assetRoot),
    tokenizerSha256: TEACHER_TOKENIZER_ASSETS.tokenizerSha256, templateSha256: TEACHER_TOKENIZER_ASSETS.templateSha256,
    runtime: tr as TokenizerConfig['runtime'] };
  const e = fields(c.embedding, ['pythonPath', 'pythonSha256', 'workerPath', 'workerSha256', 'modelDir', 'manifestPath', 'manifestSha256', 'device', 'runtime']);
  check(e.device === 'cpu', 'EMBEDDING_DEVICE');
  const er = fields(e.runtime, ['python', 'system', 'machine', 'torch', 'transformers', 'tokenizers', 'safetensors', 'torchCuda', 'torchThreads', 'torchInteropThreads']);
  for (const k of ['python', 'system', 'machine', 'torch', 'transformers', 'tokenizers', 'safetensors']) text(er[k], 128);
  check(er.torchCuda === null || (typeof er.torchCuda === 'string' && er.torchCuda.length <= 128), 'CPU_RUNTIME'); integer(er.torchThreads, 1, 1024); integer(er.torchInteropThreads, 1, 1024);
  const embedding: EmbeddingBinding = { pythonPath: absolute(e.pythonPath), pythonSha256: hash(e.pythonSha256), workerPath: absolute(e.workerPath),
    workerSha256: hash(e.workerSha256), modelDir: absolute(e.modelDir), manifestPath: absolute(e.manifestPath), manifestSha256: hash(e.manifestSha256),
    device: 'cpu', runtime: er as Record<string, string | number | null> };
  const budget = fields(c.budget, Object.keys(CONCEPT_EVAL_BUDGET));
  check(Object.entries(CONCEPT_EVAL_BUDGET).every(([k, v]) => budget[k] === v), 'BUDGET');
  return freeze({ format: 'memory-concept-capture-config-v1', owner, source: source(c.source), runtime: runtime(c.runtime),
    cohort: cohort(c.cohort), input: pin(c.input), asOf: integer(c.asOf), raw, apiKeyEnv: c.apiKeyEnv,
    tokenizer, embedding, budget: { ...CONCEPT_EVAL_BUDGET } });
}
function entityOptions(value: object): ConceptEntityOptions {
  const hasAlgorithm = Object.hasOwn(value, 'entityAlgorithm'), hasMetric = Object.hasOwn(value, 'entityMetric');
  check(hasAlgorithm || !hasMetric, 'ENTITY_ALGORITHM');
  if (!hasAlgorithm) return {};
  const entityAlgorithm = Reflect.get(value, 'entityAlgorithm'), entityMetric = Reflect.get(value, 'entityMetric');
  check(entityAlgorithm === 'anchored-diagonal-v1', 'ENTITY_ALGORITHM');
  if (hasMetric) check(entityMetric === 'fitted' || entityMetric === 'identity-ablation', 'ENTITY_METRIC');
  return { entityAlgorithm, ...(hasMetric ? { entityMetric } : {}) };
}
export function decodeConceptDeriveConfig(value: unknown): ConceptDeriveConfig {
  const optional = value !== null && typeof value === 'object' ? entityOptions(value) : {};
  const c = fields(value, ['format', 'ownerRunId', 'source', 'runtime', 'asOf', 'evaluation', 'fit', 'calibration', 'targets', 'namespace',
    ...Object.keys(optional)]);
  check(c.format === 'memory-concept-derive-config-v1', 'FORMAT');
  check((c.fit === null) === (c.calibration === null) && (c.targets === null || c.fit !== null), 'DEV_CAPTURE_PAIR');
  return freeze({ format: 'memory-concept-derive-config-v1', ownerRunId: text(c.ownerRunId, 96), source: source(c.source), runtime: runtime(c.runtime),
    asOf: integer(c.asOf), evaluation: pin(c.evaluation), fit: c.fit === null ? null : pin(c.fit),
    calibration: c.calibration === null ? null : pin(c.calibration), targets: c.targets === null ? null : pin(c.targets), namespace: text(c.namespace, 128), ...optional });
}
function samePath(a: string, b: string): boolean { return process.platform === 'win32' ? resolve(a).toLowerCase() === resolve(b).toLowerCase() : resolve(a) === resolve(b); }
function external(path: string): void {
  const rel = relative(ROOT, path);
  check((rel.startsWith('..' + sep) || isAbsolute(rel)) && !path.split(/[/\\]/u).some(p => /^onedrive(?:\s|$)/iu.test(p))
    && (process.platform !== 'win32' || /^D:[/\\]/iu.test(path)), 'PRIVATE_EXTERNAL_PATH');
}
function existing(path: string, directory = false, isExternal = true): string {
  const p = absolute(path); check(samePath(p, realpathSync(p)), 'LINK_PATH');
  for (let part = p; ; part = dirname(part)) { check(!lstatSync(part).isSymbolicLink(), 'LINK_PATH'); if (dirname(part) === part) break; }
  check(directory ? statSync(p).isDirectory() : statSync(p).isFile(), 'PATH_KIND'); if (isExternal) external(p); return p;
}
function bytes(path: string, maximum = 64 * 1024 * 1024, isExternal = true): Buffer {
  existing(path, false, isExternal); check(statSync(path).size <= maximum, 'FILE_SIZE');
  const data = readFileSync(path); check(data.length <= maximum, 'FILE_SIZE'); return data;
}
function pinned(p: ConceptFilePin, max = 64 * 1024 * 1024): Buffer {
  const data = bytes(p.path, max); check(conceptEvalSha256(data) === hash(p.sha256), 'FILE_HASH'); return data;
}
function interpreter(path: string, expected: string): void {
  const p = realpathSync(absolute(path)); check(statSync(p).isFile() && statSync(p).size <= 128 * 1024 * 1024, 'PYTHON_FILE');
  check(conceptEvalSha256(readFileSync(p)) === expected, 'PYTHON_HASH');
}
function verifyRuntime(r: Runtime, commit: string): void {
  check(r.node === process.versions.node && r.platform === process.platform && r.arch === process.arch && r.hostname === hostname(), 'RUNTIME_BINDING');
  const temp = existing(r.tempDir, true);
  check(['TEMP', 'TMP', 'TMPDIR'].every(k => process.env[k] !== undefined && samePath(process.env[k]!, temp)), 'TEMP_BINDING');
  const git = (args: string[]): string => {
    const child = spawnSync('git', ['--no-optional-locks', '-c', 'core.fsmonitor=false', ...args], { cwd: ROOT, encoding: 'utf8',
      timeout: 15000, maxBuffer: 1024 * 1024, windowsHide: true, env: { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp } });
    check(!child.error && child.status === 0 && child.signal === null, 'SOURCE_GIT'); return child.stdout.trim();
  };
  check(samePath(git(['rev-parse', '--show-toplevel']), ROOT) && git(['rev-parse', 'HEAD']) === commit
    && git(['status', '--porcelain=v1', '--untracked-files=normal']) === '', 'SOURCE_NOT_PINNED_CLEAN');
  git(['ls-files', '--error-unmatch', 'scripts/memory-concept-eval.ts', 'src/memory-fact-concepts.ts', 'src/memory-entity-resolution.ts', 'src/memory-concept-core.ts']);
}
function verifyAssets(c: ConceptCaptureConfig): void {
  check(samePath(c.embedding.workerPath, join(ROOT, 'scripts/memory-embedding-worker.py')), 'WORKER_BINDING');
  check(conceptEvalSha256(bytes(c.embedding.workerPath, 1024 * 1024, false)) === c.embedding.workerSha256, 'WORKER_HASH');
  interpreter(c.embedding.pythonPath, c.embedding.pythonSha256); interpreter(c.tokenizer.pythonPath, c.tokenizer.pythonSha256);
  pinned({ path: c.embedding.manifestPath, sha256: c.embedding.manifestSha256 }, 65536);
  existing(c.embedding.modelDir, true); existing(c.tokenizer.assetRoot, true);
  pinned({ path: join(c.tokenizer.assetRoot, 'tokenizer.json'), sha256: c.tokenizer.tokenizerSha256 }, 33554432);
  pinned({ path: join(c.tokenizer.assetRoot, 'chat_template.jinja'), sha256: c.tokenizer.templateSha256 }, 65536);
}
function save(path: string, value: unknown): void { const fd = openSync(path, 'wx'); try { writeFileSync(fd, JSON.stringify(value) + '\n'); fsyncSync(fd); } finally { closeSync(fd); } }
function atomic(path: string, value: unknown, lines = false): void {
  const next = join(dirname(path), 'tmp', path.slice(path.lastIndexOf(sep) + 1) + '.next'), fd = openSync(next, 'wx');
  try { writeFileSync(fd, lines ? (value as readonly unknown[]).map(v => JSON.stringify(v)).join('\n') + '\n' : JSON.stringify(value) + '\n'); fsyncSync(fd); }
  finally { closeSync(fd); } renameSync(next, path);
}
function freshDirectory(path: string): string { const p = absolute(path); check(!existsSync(p), 'OUTPUT_EXISTS'); existing(dirname(p), true); external(p); mkdirSync(p); mkdirSync(join(p, 'tmp')); return p; }
function filePin(path: string): ConceptFilePin { return { path, sha256: conceptEvalSha256(bytes(path)) }; }
function safeError(e: unknown): string { return e instanceof Error && /^(?:CONCEPT_EVAL|FACT_CONCEPT|LOCAL_MEMORY_EMBEDDING)_[A-Z0-9_]+$/u.test(e.message) ? e.message : 'CONCEPT_EVAL_UNAVAILABLE_OR_IO'; }
export type ConceptCaptureOutcome = Readonly<{ memoryId: string; status: 'NOT_RUN' | 'UNKNOWN' | 'INCOMPLETE' | 'COMPLETE'; reason: string | null; batch: number | null }>;
type Artifact = Readonly<{ path: string; sha256: string }>;
export type ConceptCaptureBatch = Readonly<{ number: number; memoryIds: readonly string[]; inputSha256: string;
  status: 'UNKNOWN' | 'INCOMPLETE' | 'COMPLETE'; reason: string | null;
  extraction: FactExtractionResult | null; encoding: FactEncodingResult | null; observation: RawTextRequestObservation | null;
  originalRequestPresent: boolean; localRawSettlement: 'OBSERVED' | 'PENDING' | 'NOT_ENTERED';
  localEncodingSettlement: 'OBSERVED' | 'PENDING' | 'NOT_ENTERED'; remoteModelStopped: 'NOT_PROVEN'; evidence: readonly Artifact[] }>;
export type ConceptCaptureResult = Readonly<{ mode: VectorMode; status: 'COMPLETE' | 'PARTIAL'; roster: ConceptRoster;
  outcomes: readonly ConceptCaptureOutcome[]; batches: readonly ConceptCaptureBatch[] }>;
type CaptureSinks = Readonly<{ progress(rows: readonly ConceptCaptureOutcome[]): void; batch(batch: ConceptCaptureBatch): void }>;
type CaptureDriver = Readonly<{ mode: VectorMode; ownerRunId: string; tokenizer: FactTokenizer; createRaw(): RawTextPort;
  encode(input: Parameters<typeof encodeMemoryFactPassages>[0]): Promise<FactEncodingResult>;
  source(batch: number): Parameters<typeof encodeMemoryFactPassages>[0]['source'];
  evidence(batch: number, complete: boolean, settled: boolean, count: number): readonly Artifact[];
  start: typeof startMemoryFactExtraction; timeoutMs: number; encodingMs: number; observationMs: number;
  signal?: AbortSignal; onAttempt?: (attempt: FactExtractionAttempt) => void }>;
const pendingOriginal = new Set<Promise<unknown>>();
function track<T>(promise: Promise<T>) {
  let settled = false, rejected = false, value: T | null = null;
  pendingOriginal.add(promise);
  const observed = promise.then(v => { value = v; settled = true; pendingOriginal.delete(promise); },
    () => { rejected = true; settled = true; pendingOriginal.delete(promise); });
  return { observed, read: () => ({ settled, rejected, value }) };
}
async function observeFor(observed: Promise<void>, ms: number): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try { await Promise.race([observed, new Promise<void>(done => { timer = setTimeout(done, ms); })]); }
  finally { if (timer !== undefined) clearTimeout(timer); }
}
function deadline(milliseconds: number, parent?: AbortSignal) {
  const controller = new AbortController(), end = performance.now() + milliseconds;
  const signal = parent === undefined ? controller.signal : AbortSignal.any([controller.signal, parent]);
  const timer = setTimeout(() => controller.abort(), milliseconds);
  return { signal, abort: () => controller.abort(), clear: () => clearTimeout(timer), live: () => {
    if (performance.now() >= end) controller.abort(); return !signal.aborted;
  } };
}
async function awaitAttempt<T>(tracked: ReturnType<typeof track<T>>, scope: ReturnType<typeof deadline>, observeMs: number): Promise<void> {
  let listener: (() => void) | undefined;
  const stopped = new Promise<void>(done => { listener = () => done(); scope.signal.addEventListener('abort', listener, { once: true }); if (scope.signal.aborted) listener(); });
  try {
    await Promise.race([tracked.observed, stopped]);
    if (!tracked.read().settled) { scope.abort(); await observeFor(tracked.observed, observeMs); }
  } finally { if (listener !== undefined) scope.signal.removeEventListener('abort', listener); }
}
function validateVectors(rows: readonly FactExtractionRow[], supplied: readonly PassageVector[], mode: VectorMode): readonly PassageVector[] {
  const passages = memoryFactPassages(rows), byId = new Map(supplied.map(v => [v.id, v]));
  check(passages.length <= 32 && byId.size === supplied.length && passages.length === supplied.length, 'VECTOR_COVERAGE');
  return passages.map(p => {
    const v = byId.get(p.id); check(v !== undefined, 'VECTOR_COVERAGE');
    fields(v, ['id', 'kind', 'textSha256', 'modelId', 'modelRevision', 'provenance', 'embedding384']);
    check(v.provenance === (mode === 'E5' ? 'NATIVE_E5' : SYNTHETIC), 'NATIVE_PROVENANCE');
    return capturePassageVector(v, p.id, p.kind, p.text, mode);
  });
}
function extractionRows(result: FactExtractionResult, memories: readonly FactMemory[], mode: VectorMode): void {
  fields(result, ['status', 'reason', 'rows', 'tokenizer', 'inputTokens', 'outcome', 'observation']);
  check(result.tokenizer === (mode === 'E5' ? 'ORIGINAL_EXACT_COUNTER' : SYNTHETIC)
    && Array.isArray(result.rows) && result.rows.length === memories.length, 'EXTRACTION_COVERAGE');
  check(['COMPLETE', 'INCOMPLETE'].includes(result.status) && ['NO_CALL', 'RETURNED', 'UNKNOWN'].includes(result.outcome), 'EXTRACTION_STATUS');
  if (result.status === 'COMPLETE') check(result.reason === null && result.outcome === 'RETURNED'
    && Number.isSafeInteger(result.inputTokens) && result.inputTokens! > 0 && result.inputTokens! <= 8192, 'EXTRACTION_COMPLETE');
  result.rows.forEach((r, i) => {
    fields(r, ['memory', 'status', 'reason', 'facts', 'mentions', 'claims']);
    check(canonical(factMemory(r.memory)) === canonical(memories[i]) && r.claims === 'MODEL_CLAIMS_NOT_AUTHENTICATED'
      && r.status === result.status, 'BATCH_MAPPING');
  });
  memoryFactPassages(result.rows); // Original closed fact/mention/span parser; no alternate IDs.
}
async function captureRoster(roster: ConceptRoster, driver: CaptureDriver, sinks: CaptureSinks): Promise<ConceptCaptureResult> {
  const live = roster.rows.filter(r => !r.memory.revoked), batches: ConceptCaptureBatch[] = [];
  const outcomes: ConceptCaptureOutcome[] = live.map(r => ({ memoryId: r.memory.memoryId, status: 'NOT_RUN', reason: 'NOT_STARTED', batch: null }));
  const persist = () => sinks.progress(freeze(structuredClone(outcomes)));
  persist(); // Must precede even the Raw factory, not merely the first POST.
  let raw: RawTextPort | null = null, stopped: string | null = null;
  for (let offset = 0; offset < live.length; offset += 4) {
    if (stopped !== null || driver.signal?.aborted) break;
    const number = offset / 4, memories = live.slice(offset, offset + 4).map(r => r.memory), memoryIds = memories.map(m => m.memoryId);
    memoryIds.forEach((memoryId, i) => { outcomes[offset + i] = { memoryId, status: 'UNKNOWN', reason: 'IN_FLIGHT', batch: number }; });
    persist();
    let extraction: FactExtractionResult | null = null, encoding: FactEncodingResult | null = null;
    let observation: RawTextRequestObservation | null = null, originalRequestPresent = false;
    let localRawSettlement: ConceptCaptureBatch['localRawSettlement'] = 'NOT_ENTERED';
    let localEncodingSettlement: ConceptCaptureBatch['localEncodingSettlement'] = 'NOT_ENTERED';
    let status: ConceptCaptureBatch['status'] = 'UNKNOWN', reason: string | null = 'UNAVAILABLE';
    let evidence: readonly Artifact[] = [];
    const scope = deadline(driver.timeoutMs, driver.signal);
    try {
      raw ??= driver.createRaw();
      const attempt = driver.start({ memories, raw, model: { repo: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, maxTokens: 4096 },
        tokenizer: driver.tokenizer, requestId: 'concept-' + conceptEvalSha256(JSON.stringify([driver.ownerRunId, roster.cohort, number])),
        signal: scope.signal, validateBeforeSend: scope.live, timeoutMs: driver.timeoutMs });
      driver.onAttempt?.(attempt);
      const original = attempt.originalRequest(), rawTrack = original === null ? null : track(original);
      originalRequestPresent = original !== null;
      const resultTrack = track(attempt.result);
      await awaitAttempt(resultTrack, scope, 0);
      if (!resultTrack.read().settled || (rawTrack !== null && !rawTrack.read().settled)) {
        scope.abort();
        await observeFor(Promise.all([resultTrack.observed, ...(rawTrack === null ? [] : [rawTrack.observed])]).then(() => {}), driver.observationMs);
      }
      extraction = resultTrack.read().value;
      localRawSettlement = rawTrack === null ? 'NOT_ENTERED' : rawTrack.read().settled ? 'OBSERVED' : 'PENDING';
      observation = attempt.readObservation();
      if (extraction !== null) extractionRows(extraction, memories, driver.mode);
      const nativeBound = driver.mode !== 'E5' || (observation !== null && observation.settlement === 'OBSERVED'
        && observation.actualMaxTokens === 4096 && observation.postInvocationCount === 1 && observation.diagnostic?.settled === true);
      if (!scope.live() || !resultTrack.read().settled || resultTrack.read().rejected || localRawSettlement === 'PENDING'
        || extraction === null || extraction.outcome === 'UNKNOWN' || (extraction.status === 'COMPLETE' && !nativeBound)) {
        reason = scope.signal.aborted ? 'EXTRACTION_DEADLINE_OR_CANCELLED' : 'EXTRACTION_UNKNOWN_OR_UNBOUND'; stopped = reason;
      } else if (extraction.status === 'INCOMPLETE') { status = 'INCOMPLETE'; reason = extraction.reason; }
      else {
        scope.clear();
        const encScope = deadline(driver.encodingMs, driver.signal);
        try {
          const encPromise = driver.encode({ rows: extraction.rows, source: driver.source(number), requestId: 'concept-e5-' + number,
            signal: encScope.signal, validateBeforeSend: encScope.live });
          const encTrack = track(encPromise);
          await awaitAttempt(encTrack, encScope, driver.observationMs);
          const state = encTrack.read(); encoding = state.value;
          localEncodingSettlement = state.settled ? 'OBSERVED' : 'PENDING';
          if (!encScope.live() || !state.settled || state.rejected || encoding === null) {
            reason = 'ENCODING_UNKNOWN_OR_CANCELLED'; stopped = reason;
          } else if (encoding.status === 'INCOMPLETE') { status = 'INCOMPLETE'; reason = encoding.reason; stopped = reason ?? 'ENCODING_INCOMPLETE'; }
          else {
            check(encoding.status === 'COMPLETE' && encoding.reason === null, 'ENCODING_STATUS');
            validateVectors(extraction.rows, encoding.vectors, driver.mode); status = 'COMPLETE'; reason = null;
          }
          try { evidence = driver.evidence(number, status === 'COMPLETE', state.settled, memoryFactPassages(extraction.rows).length); }
          catch (error) {
            evidence = driver.evidence(number, false, state.settled, memoryFactPassages(extraction.rows).length);
            throw error;
          }
        } finally { encScope.clear(); }
      }
    } catch (e) { scope.abort(); status = 'UNKNOWN'; reason = safeError(e); stopped = reason; }
    finally { scope.clear(); }
    const batch: ConceptCaptureBatch = freeze({ number, memoryIds, inputSha256: conceptEvalSha256(canonical(memories)), status, reason,
      extraction, encoding, observation, originalRequestPresent, localRawSettlement, localEncodingSettlement, remoteModelStopped: 'NOT_PROVEN', evidence });
    sinks.batch(batch); // Failure throws before the next batch or any status reset.
    batches.push(batch);
    memoryIds.forEach((memoryId, i) => { outcomes[offset + i] = { memoryId, status, reason, batch: number }; });
    persist();
  }
  persist();
  return freeze({ mode: driver.mode, status: outcomes.every(o => o.status === 'COMPLETE') ? 'COMPLETE' : 'PARTIAL', roster, outcomes, batches });
}
/** Tests only. No production config can select these ports or change their permanent synthetic provenance. */
export async function captureConceptsSynthetic(input: Readonly<{ kind: typeof SYNTHETIC; roster: ConceptRoster; raw: RawTextPort;
  encode(request: LocalMemoryEmbeddingRequest): Promise<LocalMemoryEmbeddingResult>; sinks?: CaptureSinks;
  start?: typeof startMemoryFactExtraction; timeoutMs?: number; observationMs?: number; signal?: AbortSignal;
  onAttempt?: (attempt: FactExtractionAttempt) => void }>): Promise<ConceptCaptureResult> {
  check(input.kind === SYNTHETIC, 'SYNTHETIC_TEST_ONLY');
  integer(input.timeoutMs ?? 600000, 1, 600000); integer(input.observationMs ?? 0, 0, 30000);
  const driver: CaptureDriver = { mode: SYNTHETIC, ownerRunId: 'synthetic-only', tokenizer: { kind: SYNTHETIC, thinking: 'off', count: () => 100 },
    createRaw: () => input.raw, start: input.start ?? startMemoryFactExtraction, encode: encodeMemoryFactPassages,
    source: () => ({ kind: SYNTHETIC, encode: input.encode }), evidence: () => [],
    timeoutMs: input.timeoutMs ?? 600000, encodingMs: input.timeoutMs ?? 600000, observationMs: input.observationMs ?? 0,
    ...(input.signal === undefined ? {} : { signal: input.signal }), ...(input.onAttempt === undefined ? {} : { onAttempt: input.onAttempt }) };
  return captureRoster(freeze(structuredClone(input.roster)), driver, input.sinks ?? { progress: () => {}, batch: () => {} });
}
type RelativePin = Readonly<{ path: string; sha256: string }>;
type CaptureIndex = Readonly<{ format: 'memory-concept-capture-index-v1'; state: 'IN_PROGRESS' | 'FROZEN';
  mode: VectorMode; qualification: typeof QUALIFICATION | typeof SYNTHETIC; cohort: ConceptCohort; asOf: number;
  config: ConceptCaptureConfig | Readonly<{ kind: typeof SYNTHETIC; sourceCommit: string }>; configSha256: string;
  sourceFiles: Readonly<Record<string, string>>; input: RelativePin; roster: RelativePin;
  outcomes: RelativePin | null; batches: readonly RelativePin[]; status: 'NOT_RUN' | 'COMPLETE' | 'PARTIAL';
  semantics: Readonly<{ revision: string; roots: string; once: string; resume: string }> }>;
export type FrozenConceptCapture = Readonly<{ indexSha256: string; mode: VectorMode; cohort: ConceptCohort; asOf: number;
  sourceCommit: string; roster: ConceptRoster; outcomes: readonly ConceptCaptureOutcome[]; batches: readonly ConceptCaptureBatch[] }>;
const sourceNames = ['scripts/memory-concept-eval.ts', 'src/memory-fact-concepts.ts', 'src/memory-entity-resolution.ts',
  'src/memory-concept-core.ts', 'src/raw-text-http.ts', 'src/local-memory-embedding.ts', 'scripts/cognitive-eval.ts', 'scripts/memory-embedding-worker.py'] as const;
function sourceFiles(): Record<string, string> { return Object.fromEntries(sourceNames.map(p => [p, conceptEvalSha256(bytes(join(ROOT, p), 4 * 1024 * 1024, false))])); }
function relativePin(output: string, name: string): RelativePin { return { path: name, sha256: conceptEvalSha256(bytes(join(output, name))) }; }
function batchName(n: number): string { return 'batch-' + String(n).padStart(4, '0') + '.json'; }
function beginCapture(output: string, roster: ConceptRoster, inputBytes: Buffer, config: CaptureIndex['config'], asOf: number,
  mode: VectorMode, configSha256: string): { initial: CaptureIndex; sinks: CaptureSinks } {
  writeFileSync(join(output, 'input.jsonl'), inputBytes, { flag: 'wx' }); save(join(output, 'roster.json'), roster);
  const initial: CaptureIndex = { format: 'memory-concept-capture-index-v1', state: 'IN_PROGRESS', mode,
    qualification: mode === 'E5' ? QUALIFICATION : SYNTHETIC, cohort: roster.cohort, asOf, config, configSha256,
    sourceFiles: mode === 'E5' ? sourceFiles() : {}, input: relativePin(output, 'input.jsonl'), roster: relativePin(output, 'roster.json'),
    outcomes: null, batches: [], status: 'NOT_RUN', semantics: {
      revision: 'FORMAL_REVISION_1_IMMUTABLE_EVALUATION_SNAPSHOT', roots: 'SOURCE_EVENT_REFERENCE_NOT_IDENTITY',
      once: 'ORIGINAL_OWNER_CONSUMPTION_FRESH_DIRECTORY_IS_NOT_GLOBAL_DEDUP', resume: 'FORBIDDEN_NO_RETRY_REBATCH_RESUME_OR_LATE_PROMOTION' } };
  save(join(output, 'INDEX.json'), initial);
  return { initial, sinks: { progress: rows => atomic(join(output, 'outcomes.jsonl'), rows, true),
    batch: batch => save(join(output, batchName(batch.number)), batch) } };
}
function endCapture(output: string, initial: CaptureIndex, result: ConceptCaptureResult): ConceptFilePin {
  const index: CaptureIndex = { ...initial, state: 'FROZEN', status: result.status,
    outcomes: relativePin(output, 'outcomes.jsonl'), batches: result.batches.map(b => relativePin(output, batchName(b.number))) };
  atomic(join(output, 'INDEX.json'), index); return filePin(join(output, 'INDEX.json'));
}
function nativeEvidence(root: string, complete: boolean, settled: boolean, count: number, binding: EmbeddingBinding): readonly Artifact[] {
  const directories = readdirSync(root).sort();
  check(directories.length <= 8 && directories.every(n => /^local-encode-[A-Za-z0-9]+$/u.test(n)), 'ENCODER_EVIDENCE');
  if (complete) check(directories.length === Math.ceil(count / 4), 'ENCODER_EVIDENCE_COVERAGE');
  const files: Artifact[] = [];
  for (const name of directories) {
    const unit = existing(join(root, name), true);
    const names = settled ? ['INDEX.json', 'input.jsonl', 'result.json', 'output/INDEX.json', 'output/report.json', 'output/embeddings.jsonl']
      : ['INDEX.json', 'input.jsonl']; // Mutable late outputs are not frozen or promoted after an UNKNOWN.
    for (const item of names) {
      const path = join(unit, item);
      if (!existsSync(path)) { check(!complete, 'ENCODER_EVIDENCE_MISSING'); continue; }
      files.push({ path: relative(dirname(dirname(root)), path).split(sep).join('/'), sha256: conceptEvalSha256(bytes(path, 2 * 1024 * 1024)) });
    }
    if (complete) {
      const report = parse(bytes(join(unit, 'output/report.json'), 262144)) as Record<string, unknown>;
      const actual = report.actual as Record<string, unknown>;
      check(canonical(actual?.environment) === canonical(binding.runtime), 'EMBEDDING_RUNTIME_BINDING');
    }
  }
  return files;
}
function readRelative(root: string, value: unknown, name: string, maximum = 64 * 1024 * 1024): Buffer {
  const p = fields(value, ['path', 'sha256']); check(p.path === name, 'CAPTURE_FILE_NAME');
  return pinned({ path: join(root, name), sha256: hash(p.sha256) }, maximum);
}
function frozenRoster(value: unknown, kind: ConceptCohort): ConceptRoster {
  const r = fields(value, ['cohort', 'rows']); check(r.cohort === kind && Array.isArray(r.rows), 'ROSTER');
  const rows = r.rows.map(value => { const x = fields(value, ['family', 'memory']); return { family: x.family === null ? null : text(x.family, 128), memory: factMemory(x.memory) }; });
  check(rows.length <= 4096 && new Set(rows.map(r => r.memory.memoryId)).size === rows.length, 'ROSTER');
  check(canonical(rows) === canonical([...rows].sort((a, b) => a.memory.memoryId.localeCompare(b.memory.memoryId, 'en'))), 'ROSTER_ORDER');
  return { cohort: kind, rows };
}
const UNIT_ARTIFACT_FILES = ['INDEX.json', 'input.jsonl', 'result.json', 'output/INDEX.json', 'output/report.json', 'output/embeddings.jsonl'] as const;
/** Verify the whole manifest before reads, then retain each exact pinned byte buffer for every consumer. */
function verifiedArtifactBytes(number: number, evidence: readonly Artifact[], expectedUnits: number | null, read: (path: string) => Uint8Array) {
  integer(number, 0, 1023);
  check(Array.isArray(evidence) && evidence.length <= 48, 'ARTIFACT_COVERAGE');
  const pins = structuredClone(evidence), paths = new Set<string>(), units = new Set<string>();
  const pattern = new RegExp('^(embedding/batch-' + String(number).padStart(4, '0')
    + '/local-encode-[A-Za-z0-9]+)/(?:INDEX\\.json|input\\.jsonl|result\\.json|output/(?:INDEX\\.json|report\\.json|embeddings\\.jsonl))$');
  for (const artifact of pins) {
    fields(artifact, ['path', 'sha256']); hash(artifact.sha256);
    const match = pattern.exec(text(artifact.path));
    check(match !== null && !paths.has(artifact.path), 'ARTIFACT_PATH'); paths.add(artifact.path); units.add(match[1]!);
  }
  check(units.size <= 8, 'ARTIFACT_COVERAGE');
  if (expectedUnits !== null) {
    integer(expectedUnits, 0, 8); check(units.size === expectedUnits, 'ARTIFACT_COVERAGE');
    for (const unit of units) check(UNIT_ARTIFACT_FILES.every(name => paths.has(unit + '/' + name)), 'ARTIFACT_UNIT_FILES');
    check(paths.size === units.size * UNIT_ARTIFACT_FILES.length, 'ARTIFACT_COVERAGE');
  }
  const data = new Map<string, Buffer>();
  for (const artifact of pins) {
    const supplied = read(artifact.path); check(supplied instanceof Uint8Array && supplied.length <= 2 * 1024 * 1024, 'FILE_SIZE');
    const captured = Buffer.from(supplied); check(conceptEvalSha256(captured) === artifact.sha256, 'FILE_HASH');
    data.set(artifact.path, captured);
  }
  return { units: [...units].sort(), data: data as ReadonlyMap<string, Buffer> };
}
/** Pure synthetic manifest checks only: no native factory, file discovery, model call or acceptance claim. */
export function inspectConceptArtifactManifestSynthetic(input: Readonly<{ kind: typeof SYNTHETIC; batchNumber: number;
  passageCount: number; evidence: readonly Artifact[]; read(path: string): Uint8Array }>) {
  check(input.kind === SYNTHETIC, 'SYNTHETIC_TEST_ONLY'); integer(input.passageCount, 0, 32);
  return { kind: SYNTHETIC, ...verifiedArtifactBytes(input.batchNumber, input.evidence, Math.ceil(input.passageCount / 4), input.read) };
}
function validateNativeArtifacts(root: string, b: ConceptCaptureBatch, config: ConceptCaptureConfig): void {
  if (b.status === 'COMPLETE') check(b.extraction !== null && b.encoding !== null, 'COMPLETE_BATCH');
  const passages = b.status === 'COMPLETE' ? memoryFactPassages(b.extraction!.rows) : [];
  const verified = verifiedArtifactBytes(b.number, b.evidence, b.status === 'COMPLETE' ? Math.ceil(passages.length / 4) : null,
    path => bytes(join(root, path), 2 * 1024 * 1024));
  if (b.status !== 'COMPLETE') return;
  const byId = new Map(b.encoding!.vectors.map(v => [v.id, v])), covered = new Set<string>();
  for (const unit of verified.units) {
    const read = (name: typeof UNIT_ARTIFACT_FILES[number], maximum: number): Buffer => {
      const data = verified.data.get(unit + '/' + name); check(data !== undefined, 'ARTIFACT_UNIT_FILES');
      check(data.length <= maximum, 'FILE_SIZE'); return data;
    };
    const idx = parse(read('INDEX.json', 16384)) as Record<string, unknown>;
    const refs = idx.candidateRefs as { id: string; revision: number }[];
    check(Array.isArray(refs) && refs.length > 0 && refs.length <= 4 && idx.workerSha256 === config.embedding.workerSha256
      && idx.manifestSha256 === config.embedding.manifestSha256, 'ENCODER_INDEX_BINDING');
    const texts = jsonLines(read('input.jsonl', 262144));
    const vectors = jsonLines(read('output/embeddings.jsonl', 262144));
    check(texts.length === refs.length + 1 && vectors.length === texts.length, 'ENCODER_ROWS');
    const q = fields(texts[0], ['id', 'text', 'kind']); check(q.id === 'query' && q.kind === 'query'
      && q.text === 'Represent the supplied independent memory passages.', 'ENCODER_QUERY');
    refs.forEach((ref, i) => {
      fields(ref, ['id', 'revision']); const p = passages.find(p => p.id === ref.id), v = byId.get(ref.id);
      check(p !== undefined && v !== undefined && ref.revision === 1 && !covered.has(ref.id), 'ENCODER_PASSAGE_BINDING'); covered.add(ref.id);
      const row = fields(texts[i + 1], ['id', 'text', 'kind']), vector = fields(vectors[i + 1], ['id', 'embedding']);
      check(row.id === 'candidate-' + i && row.kind === 'passage' && row.text === p.text && vector.id === row.id
        && canonical(vector.embedding) === canonical(v.embedding384), 'ENCODER_TEXT_VECTOR_BINDING');
    });
    const report = parse(read('output/report.json', 262144)) as Record<string, unknown>;
    const model = report.model as Record<string, unknown>, actual = report.actual as Record<string, unknown>;
    check(report.status === 'complete' && report.workerSha256 === config.embedding.workerSha256
      && model.modelId === FACT_EMBEDDING.modelId && model.revision === FACT_EMBEDDING.revision
      && model.manifestSha256 === config.embedding.manifestSha256 && canonical(actual.environment) === canonical(config.embedding.runtime), 'ENCODER_REPORT_BINDING');
  }
  check(covered.size === passages.length, 'ENCODER_COVERAGE');
}
function loadCapture(expected: ConceptFilePin, mode: VectorMode, commit: string, asOf: number): FrozenConceptCapture {
  const data = pinned(expected, 4 * 1024 * 1024), root = dirname(expected.path);
  const idx = fields(parse(data), ['format', 'state', 'mode', 'qualification', 'cohort', 'asOf', 'config', 'configSha256',
    'sourceFiles', 'input', 'roster', 'outcomes', 'batches', 'status', 'semantics']);
  check(idx.format === 'memory-concept-capture-index-v1' && idx.state === 'FROZEN' && idx.mode === mode && idx.asOf === asOf
    && idx.qualification === (mode === 'E5' ? QUALIFICATION : SYNTHETIC), 'CAPTURE_ADMISSION');
  hash(idx.configSha256); check(idx.status === 'COMPLETE' || idx.status === 'PARTIAL', 'CAPTURE_STATUS');
  const kind = cohort(idx.cohort), config = mode === 'E5' ? decodeConceptCaptureConfig(idx.config) : null;
  if (config !== null) {
    check(config.source.commit === commit && config.asOf === asOf && config.cohort === kind, 'CAPTURE_SOURCE');
    check(canonical(fields(idx.sourceFiles, sourceNames)) === canonical(sourceFiles()), 'CAPTURE_SOURCE_HASH');
  } else { const c = fields(idx.config, ['kind', 'sourceCommit']); check(c.kind === SYNTHETIC && c.sourceCommit === commit, 'SYNTHETIC_CAPTURE'); }
  const roster = frozenRoster(parse(readRelative(root, idx.roster, 'roster.json')), kind);
  const original = readRelative(root, idx.input, 'input.jsonl');
  if (config !== null) check(conceptEvalSha256(original) === config.input.sha256 && canonical(roster) === canonical(decodeConceptRoster(jsonLines(original), kind)), 'FROZEN_INPUT_BINDING');
  else check(canonical(jsonLines(original)) === canonical(roster.rows), 'SYNTHETIC_INPUT_BINDING');
  const live = roster.rows.filter(r => !r.memory.revoked), rawOutcomes = jsonLines(readRelative(root, idx.outcomes, 'outcomes.jsonl'));
  check(rawOutcomes.length === live.length && Array.isArray(idx.batches) && idx.batches.length <= Math.ceil(live.length / 4), 'CAPTURE_COVERAGE');
  const outcomes = rawOutcomes.map((value, i): ConceptCaptureOutcome => {
    const o = fields(value, ['memoryId', 'status', 'reason', 'batch']);
    check(o.memoryId === live[i]!.memory.memoryId && ['NOT_RUN', 'UNKNOWN', 'INCOMPLETE', 'COMPLETE'].includes(String(o.status)), 'OUTCOME_MAPPING');
    return { memoryId: text(o.memoryId, 128), status: o.status as ConceptCaptureOutcome['status'], reason: o.reason === null ? null : text(o.reason),
      batch: o.batch === null ? null : integer(o.batch, 0, 1023) };
  });
  const batchPins = idx.batches;
  const batches = batchPins.map((p, n): ConceptCaptureBatch => {
    const b = fields(parse(readRelative(root, p, batchName(n), 4 * 1024 * 1024)), ['number', 'memoryIds', 'inputSha256', 'status', 'reason', 'extraction',
      'encoding', 'observation', 'originalRequestPresent', 'localRawSettlement', 'localEncodingSettlement', 'remoteModelStopped', 'evidence']) as unknown as ConceptCaptureBatch;
    const memories = live.slice(n * 4, n * 4 + 4).map(r => r.memory);
    check(b.number === n && canonical(b.memoryIds) === canonical(memories.map(m => m.memoryId))
      && b.inputSha256 === conceptEvalSha256(canonical(memories)) && ['COMPLETE', 'INCOMPLETE', 'UNKNOWN'].includes(b.status)
      && b.remoteModelStopped === 'NOT_PROVEN' && Array.isArray(b.evidence), 'BATCH_MAPPING');
    check(typeof b.originalRequestPresent === 'boolean'
      && ['OBSERVED', 'PENDING', 'NOT_ENTERED'].includes(b.localRawSettlement)
      && ['OBSERVED', 'PENDING', 'NOT_ENTERED'].includes(b.localEncodingSettlement), 'BATCH_STATE');
    if (b.status !== 'COMPLETE') text(b.reason);
    if (b.status === 'UNKNOWN' || b.localRawSettlement === 'PENDING' || b.localEncodingSettlement === 'PENDING')
      check(b.status === 'UNKNOWN' && n === batchPins.length - 1, 'UNKNOWN_IS_TERMINAL');
    if (b.encoding !== null) {
      fields(b.encoding, ['status', 'reason', 'vectors']);
      check(['COMPLETE', 'INCOMPLETE'].includes(b.encoding.status) && Array.isArray(b.encoding.vectors) && b.encoding.vectors.length <= 32, 'ENCODING_SCHEMA');
      if (b.encoding.status === 'INCOMPLETE') { text(b.encoding.reason); check(b.encoding.vectors.length === 0, 'ENCODING_SCHEMA'); }
    }
    if (b.extraction !== null) extractionRows(b.extraction, memories, mode);
    if (b.status === 'COMPLETE') {
      check(b.reason === null && b.extraction?.status === 'COMPLETE' && b.encoding?.status === 'COMPLETE' && b.encoding.reason === null
        && b.originalRequestPresent && b.localRawSettlement === 'OBSERVED' && b.localEncodingSettlement === 'OBSERVED', 'COMPLETE_BATCH');
      validateVectors(b.extraction.rows, b.encoding.vectors, mode);
      if (mode === 'E5') check(b.observation?.settlement === 'OBSERVED' && b.observation.postInvocationCount === 1
        && b.observation.actualMaxTokens === 4096 && b.observation.diagnostic?.settled === true, 'NATIVE_RAW_OBSERVATION');
    }
    if (config !== null) validateNativeArtifacts(root, b, config); else check(b.evidence.length === 0, 'SYNTHETIC_EVIDENCE');
    memories.forEach((m, i) => check(outcomes[n * 4 + i]!.memoryId === m.memoryId && outcomes[n * 4 + i]!.batch === n
      && outcomes[n * 4 + i]!.status === b.status && outcomes[n * 4 + i]!.reason === b.reason, 'OUTCOME_BATCH_BINDING'));
    return b;
  });
  for (const o of outcomes.slice(batches.length * 4)) check(o.status === 'NOT_RUN' && o.batch === null, 'NOT_RUN_COVERAGE');
  check(idx.status === (outcomes.every(o => o.status === 'COMPLETE') ? 'COMPLETE' : 'PARTIAL'), 'CAPTURE_STATUS');
  return freeze({ indexSha256: expected.sha256, mode, cohort: kind, asOf, sourceCommit: commit, roster, outcomes, batches });
}
export function freezeConceptsSynthetic(output: string, result: ConceptCaptureResult, asOf: number): ConceptFilePin {
  check(result.mode === SYNTHETIC, 'SYNTHETIC_TEST_ONLY'); output = freshDirectory(output);
  const config = { kind: SYNTHETIC, sourceCommit: '0'.repeat(40) };
  const input = Buffer.from(result.roster.rows.map(r => JSON.stringify(r)).join('\n') + '\n');
  const prepared = beginCapture(output, result.roster, input, config, asOf, SYNTHETIC, conceptEvalSha256(JSON.stringify(config)));
  prepared.sinks.progress(result.outcomes); result.batches.forEach(prepared.sinks.batch);
  return endCapture(output, prepared.initial, result);
}
export function loadConceptsSynthetic(pin: ConceptFilePin, asOf: number): FrozenConceptCapture { return loadCapture(pin, SYNTHETIC, '0'.repeat(40), asOf); }
export type ConceptCaptureMetadata = Readonly<{
  indexSha256: string; mode: VectorMode; cohort: ConceptCohort; asOf: number; sourceCommit: string;
  roster: ConceptRoster; outcomes: readonly ConceptCaptureOutcome[];
  rows: readonly Readonly<{ memoryId: string; revision: number;
    facts: readonly Readonly<{ id: string; span: FactSpan }>[];
    mentions: readonly Readonly<{ id: string; span: FactSpan; context: FactSpan }>[] }>[];
}>;
/** Exposes grounded output locations only, after the original full capture admission. */
function projectCaptureMetadata(capture: FrozenConceptCapture): ConceptCaptureMetadata {
  const usable = new Map(capture.batches.filter(b => b.status === 'COMPLETE').flatMap(b =>
    b.extraction!.rows.filter(row => row.status === 'COMPLETE').map(row => [row.memory.memoryId, row] as const)));
  const projected: ConceptCaptureMetadata = {
    indexSha256: capture.indexSha256, mode: capture.mode, cohort: capture.cohort, asOf: capture.asOf, sourceCommit: capture.sourceCommit,
    roster: capture.roster, outcomes: capture.outcomes,
    rows: capture.roster.rows.map(({ memory }) => {
      const row = memory.revoked ? undefined : usable.get(memory.memoryId);
      return { memoryId: memory.memoryId, revision: memory.revision,
        facts: row?.facts.map(fact => ({ id: fact.id, span: fact.span })) ?? [],
        mentions: row?.mentions.map(mention => ({ id: mention.id, span: mention.span, context: mention.context })) ?? [] };
    }),
  };
  return freeze(structuredClone(projected));
}
export function readConceptCaptureMetadata(input: Readonly<{ pin: ConceptFilePin; sourceCommit: string; asOf: number }>): ConceptCaptureMetadata {
  return projectCaptureMetadata(loadCapture(input.pin, 'E5', input.sourceCommit, input.asOf));
}
export function readConceptCaptureMetadataSynthetic(pin: ConceptFilePin, asOf: number): ConceptCaptureMetadata {
  return projectCaptureMetadata(loadConceptsSynthetic(pin, asOf));
}
export type ConceptTargetRef = Readonly<{ memoryId: string; revision: number; itemId: string; span: FactSpan; passageSha256: string }>;
type PairTarget = Readonly<{ targetId: string; family: string; left: ConceptTargetRef; right: ConceptTargetRef; sameEntity: boolean }>;
type CalibrationTarget = Readonly<{ targetId: string; family: string; query: ConceptTargetRef;
  candidates: readonly Readonly<{ concept: string; ref: ConceptTargetRef }>[]; expectedConcept: string | null }>;
export type ConceptTargets = Readonly<{ version: 1; labelDeclarationSha256: string; selectionRuleSha256: string;
  fitCaptureIndexSha256: string; calibrationCaptureIndexSha256: string; fitFamilies: readonly string[]; calibrationFamilies: readonly string[];
  entityPairs: Readonly<{ fit: readonly PairTarget[]; calibration: readonly PairTarget[] }>; conceptCalibration: readonly CalibrationTarget[] }>;
function targetRef(value: unknown): ConceptTargetRef {
  const r = fields(value, ['memoryId', 'revision', 'itemId', 'span', 'passageSha256']);
  check(Array.isArray(r.span) && r.span.length === 2, 'TARGET_SPAN');
  const start = integer(r.span[0], 0, 32767), end = integer(r.span[1], 1, 32768); check(start < end, 'TARGET_SPAN');
  return { memoryId: text(r.memoryId, 128), revision: integer(r.revision, 1), itemId: text(r.itemId, 32), span: [start, end], passageSha256: hash(r.passageSha256) };
}
export function decodeConceptTargets(value: unknown): ConceptTargets {
  const t = fields(value, ['version', 'labelDeclarationSha256', 'selectionRuleSha256', 'fitCaptureIndexSha256', 'calibrationCaptureIndexSha256',
    'fitFamilies', 'calibrationFamilies', 'entityPairs', 'conceptCalibration']);
  check(t.version === 1, 'TARGET_VERSION'); const e = fields(t.entityPairs, ['fit', 'calibration']);
  // Check the full supplied denominators before matching; never truncate a cap failure or an unmatched candidate.
  check(Array.isArray(e.fit) && e.fit.length <= 4096 && Array.isArray(e.calibration) && e.calibration.length <= 4096
    && Array.isArray(t.conceptCalibration) && t.conceptCalibration.length <= 256, 'TARGET_CAP');
  const ids = new Set<string>(), pairs = new Set<string>(), queries = new Set<string>();
  const identity = (r: Record<string, unknown>) => {
    const targetId = text(r.targetId, 128), family = text(r.family, 128); check(!ids.has(targetId), 'DUPLICATE_TARGET'); ids.add(targetId); return { targetId, family };
  };
  const pair = (value: unknown): PairTarget => {
    const p = fields(value, ['targetId', 'family', 'left', 'right', 'sameEntity']), named = identity(p);
    const left = targetRef(p.left), right = targetRef(p.right), refs = [canonical(left), canonical(right)].sort();
    const key = canonical(refs); check(refs[0] !== refs[1] && !pairs.has(key), 'DUPLICATE_OR_CONFLICTING_PAIR'); pairs.add(key);
    check(typeof p.sameEntity === 'boolean', 'EXPLICIT_PAIR_LABEL'); return { ...named, left, right, sameEntity: p.sameEntity };
  };
  const fit = e.fit.map(pair), calibration = e.calibration.map(pair);
  const conceptCalibration = t.conceptCalibration.map((value): CalibrationTarget => {
    const c = fields(value, ['targetId', 'family', 'query', 'candidates', 'expectedConcept']), named = identity(c), query = targetRef(c.query);
    const key = canonical(query); check(!queries.has(key), 'DUPLICATE_QUERY'); queries.add(key);
    check(Array.isArray(c.candidates) && c.candidates.length >= 1 && c.candidates.length <= 128, 'CANDIDATE_CAP');
    const candidates = c.candidates.map(v => { const p = fields(v, ['concept', 'ref']); return { concept: text(p.concept, 128), ref: targetRef(p.ref) }; });
    check(new Set(candidates.map(p => p.concept)).size === candidates.length, 'DUPLICATE_CONCEPT');
    const expectedConcept = c.expectedConcept === null ? null : text(c.expectedConcept, 128);
    check(expectedConcept === null || candidates.some(c => c.concept === expectedConcept), 'EXPLICIT_CONCEPT_LABEL');
    return { ...named, query, candidates, expectedConcept };
  });
  const families = (v: unknown, max: number): string[] => { check(Array.isArray(v) && v.length <= max, 'FAMILIES');
    const f = v.map(x => text(x, 128)); check(new Set(f).size === f.length, 'DUPLICATE_FAMILY'); return f; };
  const fitFamilies = families(t.fitFamilies, 24), calibrationFamilies = families(t.calibrationFamilies, 12);
  check(!calibrationFamilies.some(f => fitFamilies.includes(f)), 'FAMILY_LEAK');
  return freeze({ version: 1, labelDeclarationSha256: hash(t.labelDeclarationSha256), selectionRuleSha256: hash(t.selectionRuleSha256),
    fitCaptureIndexSha256: hash(t.fitCaptureIndexSha256), calibrationCaptureIndexSha256: hash(t.calibrationCaptureIndexSha256),
    fitFamilies, calibrationFamilies, entityPairs: { fit, calibration }, conceptCalibration });
}
type TargetCoverageRow = Readonly<{ targetId: string; family: string; kind: 'ENTITY_FIT' | 'ENTITY_CALIBRATION' | 'CONCEPT_CALIBRATION';
  status: 'MATCHED' | 'UNMATCHED'; reason: string | null }>;
type BoundItem = Readonly<{ row: FactExtractionRow; passage: BoundDevPassage; index: number }>;
function familiesOf(capture: FrozenConceptCapture): string[] { return [...new Set(capture.roster.rows.flatMap(r => r.family === null ? [] : [r.family]))].sort(); }
function bindRef(capture: FrozenConceptCapture, family: string, ref: ConceptTargetRef, kind: 'mention' | 'atom'): BoundItem | null {
  const roster = capture.roster.rows.find(r => r.memory.memoryId === ref.memoryId);
  if (!roster) return null;
  check(roster.family === family, 'TARGET_FAMILY_BINDING');
  if (roster.memory.revision !== ref.revision || roster.memory.revoked) return null;
  const batch = capture.batches.find(b => b.memoryIds.includes(ref.memoryId));
  if (batch?.status !== 'COMPLETE' || batch.extraction === null || batch.encoding === null) return null;
  const row = batch.extraction.rows.find(r => r.memory.memoryId === ref.memoryId); if (!row || row.status !== 'COMPLETE') return null;
  const items = kind === 'atom' ? row.facts : row.mentions, index = items.findIndex(i => i.id === ref.itemId), item = items[index];
  if (!item || canonical(item.span) !== canonical(ref.span)) return null;
  const passage = memoryFactPassages([row])[kind === 'atom' ? index : row.facts.length + index];
  if (!passage || passage.textSha256 !== ref.passageSha256) return null;
  const vector = batch.encoding.vectors.find(v => v.id === passage.id); if (!vector) return null;
  capturePassageVector(vector, passage.id, kind, passage.text, capture.mode);
  return { row, index, passage: { id: passage.id, text: passage.text, vector } };
}
function mentionPoint(bound: BoundItem): EntityMentionPoint {
  const m = bound.row.mentions[bound.index]!;
  return { id: bound.passage.id, surface: bound.row.memory.originalText.slice(...m.span), context: bound.passage.text,
    start: m.span[0] - m.context[0], end: m.span[1] - m.context[0], kind: m.kind, entityType: m.entityType,
    canonical: m.canonical, unresolved: m.unresolved, identity: m.identity === null ? null : {
      namespace: m.identity.namespace, value: m.identity.value, span: [m.identity.span[0] - m.context[0], m.identity.span[1] - m.context[0]] }, vector: bound.passage.vector };
}
function bindTargets(targets: ConceptTargets | null, fit: FrozenConceptCapture | null, calibration: FrozenConceptCapture | null) {
  const pairs: { fit: EntityTrainingPair[]; calibration: EntityTrainingPair[] } = { fit: [], calibration: [] };
  const samples: FactConceptDevSample[] = [], coverage: TargetCoverageRow[] = [];
  if (targets === null) return { pairs, samples, coverage };
  check(fit !== null && calibration !== null && targets.fitCaptureIndexSha256 === fit.indexSha256
    && targets.calibrationCaptureIndexSha256 === calibration.indexSha256, 'TARGET_CAPTURE_HASH');
  check(canonical([...targets.fitFamilies].sort()) === canonical(familiesOf(fit))
    && canonical([...targets.calibrationFamilies].sort()) === canonical(familiesOf(calibration)), 'TARGET_FAMILY_ROSTER');
  for (const [split, capture, kind] of [['fit', fit, 'ENTITY_FIT'], ['calibration', calibration, 'ENTITY_CALIBRATION']] as const) {
    for (const target of targets.entityPairs[split]) {
      check(familiesOf(capture).includes(target.family), 'TARGET_FAMILY');
      const left = bindRef(capture, target.family, target.left, 'mention'), right = bindRef(capture, target.family, target.right, 'mention');
      const matched = left !== null && right !== null;
      coverage.push({ targetId: target.targetId, family: target.family, kind, status: matched ? 'MATCHED' : 'UNMATCHED', reason: matched ? null : 'EXACT_REFERENCE_NOT_MATCHED' });
      if (left !== null && right !== null) pairs[split].push({ family: target.family, left: mentionPoint(left), right: mentionPoint(right), sameEntity: target.sameEntity });
    }
  }
  for (const target of targets.conceptCalibration) {
    check(familiesOf(calibration).includes(target.family), 'TARGET_FAMILY');
    const query = bindRef(calibration, target.family, target.query, 'atom');
    const candidates = target.candidates.map(c => ({ concept: c.concept, bound: bindRef(calibration, target.family, c.ref, 'atom') }));
    const matched = query !== null && candidates.every(c => c.bound !== null);
    coverage.push({ targetId: target.targetId, family: target.family, kind: 'CONCEPT_CALIBRATION', status: matched ? 'MATCHED' : 'UNMATCHED', reason: matched ? null : 'EXACT_REFERENCE_NOT_MATCHED' });
    if (query !== null && matched) samples.push({ family: target.family, query: query.passage,
      candidates: candidates.map(c => ({ concept: c.concept, passage: c.bound!.passage })), expectedConcept: target.expectedConcept });
  }
  return { pairs, samples, coverage };
}
function isolateCaptures(evaluation: FrozenConceptCapture, fit: FrozenConceptCapture | null, calibration: FrozenConceptCapture | null): void {
  check(['formal', 'holdout'].includes(evaluation.cohort) && (fit === null) === (calibration === null), 'EVALUATION_COHORT');
  if (fit !== null && calibration !== null) {
    check(fit.cohort === 'fit' && calibration.cohort === 'calibration', 'DEV_COHORT');
    const all = [evaluation, fit, calibration], families = new Set<string>(), ids = new Set<string>();
    for (const capture of all) {
      check(capture.mode === evaluation.mode && capture.sourceCommit === evaluation.sourceCommit && capture.asOf === evaluation.asOf, 'CAPTURE_BINDING');
      for (const family of familiesOf(capture)) { check(!families.has(family), 'FAMILY_LEAK'); families.add(family); }
      for (const row of capture.roster.rows) { check(!ids.has(row.memory.memoryId), 'MEMORY_SPLIT_LEAK'); ids.add(row.memory.memoryId); }
    }
  }
}
type DeriveFactories = Readonly<{ fit: typeof fitEntityPairScorer; calibrate: typeof calibrateFactConcepts; index: typeof createMemoryFactConceptIndex }>;
const originalFactories: DeriveFactories = { fit: fitEntityPairScorer, calibrate: calibrateFactConcepts, index: createMemoryFactConceptIndex };
function deriveCaptures(evaluation: FrozenConceptCapture, fit: FrozenConceptCapture | null, calibration: FrozenConceptCapture | null,
  targets: ConceptTargets | null, namespace: string, factories: DeriveFactories, options: ConceptEntityOptions = {}) {
  isolateCaptures(evaluation, fit, calibration);
  const bound = bindTargets(targets, fit, calibration), mode = evaluation.mode;
  // Both genuine handles are issued anew in this process. Serialized scorer/calibration JSON is never accepted as a handle.
  const scorer = factories.fit({ mode, fit: bound.pairs.fit, calibration: bound.pairs.calibration,
    ...(options.entityAlgorithm === undefined ? {} : { algorithm: options.entityAlgorithm,
      ...(options.entityMetric === undefined ? {} : { metric: options.entityMetric }) }) });
  const factCalibration = factories.calibrate({ mode, devSamples: bound.samples });
  const index = factories.index({ namespace, mode, forgetHalfLifeMs: CONCEPT_EVAL_BUDGET.forgetHalfLifeMs, entityScorer: scorer, factCalibration });
  const rows: FactExtractionRow[] = [], vectors: PassageVector[] = [];
  const extracted = new Map(evaluation.batches.filter(b => b.status === 'COMPLETE').flatMap(b => b.extraction!.rows.map(r => [r.memory.memoryId, r] as const)));
  const capturedOutcomes = new Map(evaluation.outcomes.map(o => [o.memoryId, o]));
  for (const r of evaluation.roster.rows.filter(r => !r.memory.revoked)) {
    const outcome = capturedOutcomes.get(r.memory.memoryId)!;
    rows.push(extracted.get(r.memory.memoryId) ?? { memory: r.memory, status: 'INCOMPLETE', reason: outcome.reason ?? outcome.status,
      facts: [], mentions: [], claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' });
  }
  evaluation.batches.filter(b => b.status === 'COMPLETE').forEach(b => vectors.push(...b.encoding!.vectors));
  const snapshot = index.upsert({ rows, vectors, asOf: evaluation.asOf }); // Exactly one upsert. Never call snapshot() or rebuild again.
  check(snapshot.rows.length === rows.length && new Set(snapshot.rows.map(r => r.memoryId)).size === rows.length, 'DERIVE_COVERAGE');
  const byId = new Map(snapshot.rows.map(r => [r.memoryId, r]));
  const outcomes = rows.map(r => {
    const capture = capturedOutcomes.get(r.memory.memoryId)!, core = byId.get(r.memory.memoryId); check(core !== undefined, 'DERIVE_COVERAGE');
    const status = capture.status === 'COMPLETE' ? core.status : capture.status;
    const complete = status === 'COMPLETE' || status === 'NO_ASSERTION';
    return { memoryId: r.memory.memoryId, status, reason: capture.status === 'COMPLETE' ? core.reason : capture.reason,
      capture, core, predictionMeaning: complete ? 'ORIGINAL_CORE_HISTORICAL_CONCEPTS' : 'SCORER_ZERO_PREDICTION_PLACEHOLDER_NOT_NO_ASSERTION',
      concepts: complete ? core.concepts : [] };
  });
  const matched = bound.coverage.filter(r => r.status === 'MATCHED').length;
  return freeze({ mode, status: outcomes.every(o => o.status === 'COMPLETE' || o.status === 'NO_ASSERTION')
      && snapshot.status === 'COMPLETE' && matched === bound.coverage.length ? 'COMPLETE' as const : 'PARTIAL' as const,
    denominator: rows.length, predictions: outcomes.map(o => ({ memoryId: o.memoryId, concepts: o.concepts })), outcomes, snapshot,
    entityScorer: scorer, factCalibration: factCalibration.calibration,
    targetCoverage: { total: bound.coverage.length, matched, unmatched: bound.coverage.length - matched, rows: bound.coverage },
    calibrationScope: 'MATCHED_TARGETS_ONLY_NOT_FULL_DENOMINATOR_ACCEPTANCE', calibrationCandidates: 'SINGLE_BOUND_ATOMS_NOT_CENTROIDS',
    targetDeclaration: targets === null ? null : { labelDeclarationSha256: targets.labelDeclarationSha256, selectionRuleSha256: targets.selectionRuleSha256,
      provenance: 'OWNER_DECLARED_INDEPENDENT_GRAPH_AND_SELECTION_RULE_FROZEN_BEFORE_MODEL_RESULTS_NOT_AUTHENTICATED' },
    entityCoverage: snapshot.entityResolution?.coverage ?? 'NOT_RUN', candidateLimited: snapshot.entityResolution?.candidateLimited ?? null });
}
export function deriveConceptsSynthetic(input: Readonly<{ kind: typeof SYNTHETIC; evaluation: FrozenConceptCapture;
  fit?: FrozenConceptCapture | null; calibration?: FrozenConceptCapture | null; targets?: unknown; factories?: Partial<DeriveFactories> } & ConceptEntityOptions>) {
  check(input.kind === SYNTHETIC && input.evaluation.mode === SYNTHETIC
    && (input.fit == null || input.fit.mode === SYNTHETIC) && (input.calibration == null || input.calibration.mode === SYNTHETIC), 'SYNTHETIC_TEST_ONLY');
  return deriveCaptures(input.evaluation, input.fit ?? null, input.calibration ?? null,
    input.targets == null ? null : decodeConceptTargets(input.targets), 'synthetic-consumer', { ...originalFactories, ...input.factories }, entityOptions(input));
}
/** Production CLI: capture|derive --config ABS_CONFIG --out-dir ABS_FRESH. No injection flags, resume or environment discovery. */
export async function runMemoryConceptEval(argv: readonly string[]): Promise<number> {
  let output: string | null = null;
  const abort = new AbortController(), cancel = () => abort.abort();
  const previous = { TEMP: process.env.TEMP, TMP: process.env.TMP, TMPDIR: process.env.TMPDIR };
  process.once('SIGINT', cancel); process.once('SIGTERM', cancel);
  try {
    check(argv.length === 5 && (argv[0] === 'capture' || argv[0] === 'derive') && argv[1] === '--config' && argv[3] === '--out-dir', 'ARGUMENTS');
    const configBytes = bytes(absolute(argv[2]), 4 * 1024 * 1024), configValue = parse(configBytes);
    if (argv[0] === 'capture') {
      const c = decodeConceptCaptureConfig(configValue);
      verifyRuntime(c.runtime, c.source.commit); verifyAssets(c);
      const inputBytes = pinned(c.input, 32 * 1024 * 1024), roster = decodeConceptRoster(jsonLines(inputBytes), c.cohort);
      output = freshDirectory(absolute(argv[4]));
      const prepared = beginCapture(output, roster, inputBytes, c, c.asOf, 'E5', conceptEvalSha256(configBytes));
      prepared.sinks.progress(roster.rows.filter(r => !r.memory.revoked).map(r => ({ memoryId: r.memory.memoryId, status: 'NOT_RUN', reason: 'NOT_STARTED', batch: null })));
      const root = output, temporary = join(root, 'tmp'), embeddingRoot = join(root, 'embedding'); mkdirSync(embeddingRoot);
      for (const key of ['TEMP', 'TMP', 'TMPDIR']) process.env[key] = temporary;
      // Only this explicitly selected variable is read. Its value never enters files, errors or stdout.
      const apiKey = c.apiKeyEnv === null ? undefined : process.env[c.apiKeyEnv];
      if (c.apiKeyEnv !== null) check(typeof apiKey === 'string' && apiKey.length > 0, 'API_KEY_UNAVAILABLE');
      const driver: CaptureDriver = { mode: 'E5', ownerRunId: c.owner.ownerRunId,
        tokenizer: { kind: 'ORIGINAL_EXACT_COUNTER', config: { pythonPath: c.tokenizer.pythonPath,
          assetRoot: c.tokenizer.assetRoot, runtime: c.tokenizer.runtime }, thinking: 'off' },
        createRaw: () => createRawTextHttpPortWithDiagnostics(c.raw, apiKey === undefined ? {} : { apiKey }).port,
        start: startMemoryFactExtraction, encode: encodeMemoryFactPassages,
        source(number) {
          const evidenceRoot = join(embeddingRoot, 'batch-' + String(number).padStart(4, '0')); mkdirSync(evidenceRoot);
          const config: LocalMemoryEmbeddingConfig = { pythonPath: c.embedding.pythonPath, workerPath: c.embedding.workerPath,
            modelDir: c.embedding.modelDir, manifestPath: c.embedding.manifestPath, manifestSha256: c.embedding.manifestSha256,
            device: c.embedding.device, evidenceRoot, evidenceMode: 'evaluation-replay' };
          return { kind: 'NATIVE_E5', config };
        },
        evidence: (number, complete, settled, count) => nativeEvidence(join(embeddingRoot, 'batch-' + String(number).padStart(4, '0')), complete, settled, count, c.embedding),
        timeoutMs: CONCEPT_EVAL_BUDGET.extractionTimeoutMs, encodingMs: CONCEPT_EVAL_BUDGET.encodingTimeoutMs,
        observationMs: CONCEPT_EVAL_BUDGET.settlementObservationMs, signal: abort.signal };
      const result = await captureRoster(roster, driver, prepared.sinks);
      const index = endCapture(root, prepared.initial, result);
      save(join(root, 'result.json'), { phase: 'capture', status: result.status, indexSha256: index.sha256, mode: result.mode,
        totalSourceRows: roster.rows.length, revoked: roster.rows.filter(r => r.memory.revoked).length, denominator: result.outcomes.length,
        batches: result.batches.length, qualification: QUALIFICATION, localPhysicalSettlementDoesNotProveRemoteStop: true });
      process.stdout.write(JSON.stringify({ phase: 'capture', status: result.status, indexSha256: index.sha256, denominator: result.outcomes.length }) + '\n');
      return result.status === 'COMPLETE' ? 0 : 2;
    }
    const c = decodeConceptDeriveConfig(configValue); verifyRuntime(c.runtime, c.source.commit);
    const evaluation = loadCapture(c.evaluation, 'E5', c.source.commit, c.asOf);
    const fit = c.fit === null ? null : loadCapture(c.fit, 'E5', c.source.commit, c.asOf);
    const calibration = c.calibration === null ? null : loadCapture(c.calibration, 'E5', c.source.commit, c.asOf);
    const targets = c.targets === null ? null : decodeConceptTargets(parse(pinned(c.targets, 16 * 1024 * 1024)));
    isolateCaptures(evaluation, fit, calibration);
    output = freshDirectory(absolute(argv[4]));
    const index = { format: 'memory-concept-derive-index-v1', state: 'IN_PROGRESS', config: c, configSha256: conceptEvalSha256(configBytes),
      qualification: QUALIFICATION, sourceFiles: sourceFiles(), resume: 'FORBIDDEN', files: [] as RelativePin[] };
    save(join(output, 'INDEX.json'), index);
    const roster = evaluation.roster.rows.filter(r => !r.memory.revoked);
    const zero = roster.map(r => ({ memoryId: r.memory.memoryId, concepts: [] }));
    atomic(join(output, 'predictions.jsonl'), zero, true);
    atomic(join(output, 'outcomes.jsonl'), roster.map(r => ({ memoryId: r.memory.memoryId, status: 'NOT_RUN', reason: 'NOT_STARTED' })), true);
    atomic(join(output, 'outcomes.jsonl'), roster.map(r => ({ memoryId: r.memory.memoryId, status: 'UNKNOWN', reason: 'IN_FLIGHT' })), true);
    check(!abort.signal.aborted, 'CANCELLED');
    const result = deriveCaptures(evaluation, fit, calibration, targets, c.namespace, originalFactories, c);
    atomic(join(output, 'outcomes.jsonl'), result.outcomes, true); atomic(join(output, 'predictions.jsonl'), result.predictions, true);
    save(join(output, 'snapshot.json'), result.snapshot);
    const { outcomes: _outcomes, predictions: _predictions, snapshot: _snapshot, ...summary } = result;
    save(join(output, 'result.json'), { ...summary, phase: 'derive', qualification: QUALIFICATION,
      calibrationHandle: 'RECOMPUTED_IN_PROCESS_FROM_FROZEN_DEVELOPMENT_NOT_DESERIALIZED', modelCalls: 0, embeddingCalls: 0, upserts: 1 });
    atomic(join(output, 'INDEX.json'), { ...index, state: 'FROZEN', files: ['outcomes.jsonl', 'predictions.jsonl', 'snapshot.json', 'result.json'].map(n => relativePin(output!, n)) });
    process.stdout.write(JSON.stringify({ phase: 'derive', status: result.status, denominator: result.denominator,
      indexSha256: filePin(join(output, 'INDEX.json')).sha256, targetCoverage: { total: result.targetCoverage.total, matched: result.targetCoverage.matched } }) + '\n');
    return result.status === 'COMPLETE' ? 0 : 2;
  } catch (e) {
    const code = safeError(e);
    if (output !== null) { try { save(join(output, 'failure.json'), { code, status: 'PARTIAL', resume: 'FORBIDDEN', previousArtifacts: 'PRESERVED' }); } catch { /* Preserve the initial failure and partial writes. */ } }
    process.stderr.write(code + '\n'); return 2;
  } finally {
    process.removeListener('SIGINT', cancel); process.removeListener('SIGTERM', cancel);
    for (const key of ['TEMP', 'TMP', 'TMPDIR'] as const) { if (previous[key] === undefined) delete process.env[key]; else process.env[key] = previous[key]; }
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) process.exitCode = await runMemoryConceptEval(process.argv.slice(2));
