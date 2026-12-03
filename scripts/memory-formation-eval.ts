/** Once-only MEMFORM consumer. Semantic output is not a Store write or authenticated model receipt. */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, lstatSync, mkdirSync, openSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createMemoryFormation } from '../src/memory-formation.ts';
import type { FormationBank, FormationDialogue, FormationEncoderIdentity, FormationOutput,
  FormationPublicMemory, FormationResult, FormationDiagnostic, MemoryFormationConfig, FormationStructuredOutput } from '../src/memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextHttpDiagnosticHandle, RawTextMessage } from '../src/raw-text-http.ts';
import { createLocalMemoryEmbedding } from '../src/local-memory-embedding.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';
import { canonical, parseJson } from '../src/wf1-json.ts';
import { loadRetrievalVectorBank } from './memory-retrieval-eval.ts';
import type { PreparedRetrieval, RetrievalVectorBank } from './memory-retrieval-eval.ts';

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const FORMAT = 'memory-formation-eval-v1';
const QUALIFICATION = 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION';
const LANGUAGES = ['zh', 'en', 'ja', 'mixed'];
const MEMORY_KEYS = ['memoryId', 'sourceEventId', 'lang', 'kind', 'basis', 'statement', 'createdAt', 'validFrom', 'validTo', 'revoked'];
const BUDGET = Object.freeze({ contextTokens: 12288, dialogueTimeoutMs: 900000,
  settlementObservationMs: 30000, tokenizerTimeoutMs: 15000 });
type FilePin = Readonly<{ path: string; sha256: string }>;
type TokenizerConfig = Readonly<{ pythonPath: string; pythonSha256: string; assetRoot: string;
  tokenizerSha256: string; templateSha256: string;
  runtime: Readonly<{ python: string; tokenizers: string; jinja2: string; markupsafe: string }> }>;
export type FormationEvalProfile = 'schema-probe-3';
export type FormationEvalConfig = Readonly<{
  format: typeof FORMAT;
  owner: Readonly<{ ownerRunId: string; operatorId: string; qualification: typeof QUALIFICATION;
    backend: Readonly<{ runtimeId: string; device: string; modelId: string; modelRevision: string }> }>;
  source: Readonly<{ commit: string }>;
  runtime: Readonly<{ node: string; platform: string; arch: string }>;
  inputs: Readonly<{ dialogues: FilePin; memories: FilePin; prepared: FilePin; prepareResult: FilePin; vectorManifest: FilePin }>;
  raw: RawTextHttpConfig;
  tokenizer: TokenizerConfig;
  embedding: Readonly<{ pythonPath: string; pythonSha256: string; workerPath: string; workerSha256: string;
    modelDir: string; manifestPath: string; manifestSha256: string; device: 'cpu' }>;
  budget: typeof BUDGET;
  /** Explicit synthetic-evaluation body capture only. Absent and off retain the old output shape. */
  diagnostics?: 'off' | 'synthetic-eval-v1';
  structuredOutput?: FormationStructuredOutput;
  /** Explicit three-dialogue synthetic probe; absence preserves the formal 60-dialogue profile. */
  profile?: FormationEvalProfile;
}>;

class EvalError extends Error { constructor(code: string) { super('MEMFORM_EVAL_' + code); } }
function check(value: unknown, code: string): asserts value { if (!value) throw new EvalError(code); }
const sha = (value: string | Uint8Array): string => createHash('sha256').update(value).digest('hex');
function fields(value: unknown, keys: readonly string[]): Record<string, unknown> {
  check(value !== null && typeof value === 'object' && !Array.isArray(value), 'FIELDS');
  check(Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key)), 'FIELDS');
  return value as Record<string, unknown>;
}
function text(value: unknown, maximum = 4096): string {
  check(typeof value === 'string' && value.trim().length > 0 && value.length <= maximum
    && !value.includes('\0') && Buffer.from(value, 'utf8').toString('utf8') === value, 'TEXT'); return value;
}
function id(value: unknown): string {
  const s = text(value, 120); check(/^[A-Za-z0-9][A-Za-z0-9._:-]*$/u.test(s), 'ID'); return s;
}
function hash(value: unknown): string { const s = text(value, 64); check(/^[a-f0-9]{64}$/u.test(s), 'HASH'); return s; }
function absolute(value: unknown): string { const s = text(value); check(isAbsolute(s), 'ABSOLUTE_PATH'); return resolve(s); }
function day(value: unknown): string {
  const s = text(value, 10), ms = Date.parse(s + 'T00:00:00.000Z');
  check(/^\d{4}-\d{2}-\d{2}$/u.test(s) && Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 10) === s, 'DATE'); return s;
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value); } return value;
}
function pin(value: unknown): FilePin { const p = fields(value, ['path', 'sha256']); return { path: absolute(p.path), sha256: hash(p.sha256) }; }
function json(data: Uint8Array): unknown {
  const s = new TextDecoder('utf-8', { fatal: true }).decode(data);
  // These configuration/public-input contracts contain integers only. Duplicate keys are rejected by the original parser.
  return parseJson(s, { bytes: 16 * 1024 * 1024, depth: 24, nodes: 200000, stringBytes: 131072 });
}
export function verifyFormationPinnedBytes(data: Uint8Array, expected: string): void {
  check(sha(data) === hash(expected), 'FILE_HASH');
}
function diagnosticMode(value: unknown): 'off' | 'synthetic-eval-v1' {
  check(value === 'off' || value === 'synthetic-eval-v1', 'DIAGNOSTICS'); return value;
}
function structuredOutputMode(value: unknown): FormationStructuredOutput {
  check(value === 'off' || value === 'json-schema-v1', 'STRUCTURED_OUTPUT'); return value;
}
function evalProfile(value: unknown): FormationEvalProfile {
  check(value === 'schema-probe-3', 'PROFILE'); return value;
}
function probeModes(profile: FormationEvalProfile | undefined, structuredOutput: unknown, diagnostics: unknown): void {
  if (profile !== undefined) check(structuredOutput === 'json-schema-v1' && diagnostics === 'synthetic-eval-v1', 'PROBE_MODES');
}
export function decodeFormationEvalConfig(input: unknown): FormationEvalConfig {
  const hasDiagnostics = input !== null && typeof input === 'object' && Object.hasOwn(input, 'diagnostics');
  const hasStructuredOutput = input !== null && typeof input === 'object' && Object.hasOwn(input, 'structuredOutput');
  const hasProfile = input !== null && typeof input === 'object' && Object.hasOwn(input, 'profile');
  const c = fields(input, ['format', 'owner', 'source', 'runtime', 'inputs', 'raw', 'tokenizer', 'embedding', 'budget',
    ...(hasDiagnostics ? ['diagnostics'] : []), ...(hasStructuredOutput ? ['structuredOutput'] : []), ...(hasProfile ? ['profile'] : [])]);
  const optionalProfile = hasProfile ? { profile: evalProfile(c.profile) } : {};
  probeModes(optionalProfile.profile, c.structuredOutput, c.diagnostics);
  const optionalDiagnostics = hasDiagnostics ? { diagnostics: diagnosticMode(c.diagnostics) } : {};
  const optionalStructuredOutput = hasStructuredOutput ? { structuredOutput: structuredOutputMode(c.structuredOutput) } : {};
  check(c.format === FORMAT, 'FORMAT');
  const o = fields(c.owner, ['ownerRunId', 'operatorId', 'qualification', 'backend']);
  const backend = fields(o.backend, ['runtimeId', 'device', 'modelId', 'modelRevision']);
  check(o.qualification === QUALIFICATION && backend.modelId === STUDENT_TARGET.repo
    && backend.modelRevision === STUDENT_TARGET.revision, 'OWNER_BINDING');
  const owner = { ownerRunId: id(o.ownerRunId), operatorId: id(o.operatorId), qualification: QUALIFICATION,
    backend: { runtimeId: text(backend.runtimeId, 256), device: text(backend.device, 256),
      modelId: STUDENT_TARGET.repo, modelRevision: STUDENT_TARGET.revision } } as const;
  const s = fields(c.source, ['commit']);
  check(typeof s.commit === 'string' && /^[a-f0-9]{40}$/u.test(s.commit), 'SOURCE_COMMIT');
  const r = fields(c.runtime, ['node', 'platform', 'arch']);
  const runtime = { node: text(r.node, 32), platform: text(r.platform, 32), arch: text(r.arch, 32) };
  const i = fields(c.inputs, ['dialogues', 'memories', 'prepared', 'prepareResult', 'vectorManifest']);
  const inputs = { dialogues: pin(i.dialogues), memories: pin(i.memories), prepared: pin(i.prepared),
    prepareResult: pin(i.prepareResult), vectorManifest: pin(i.vectorManifest) };
  const raw = fields(c.raw, ['endpoint', 'model', 'protocol', 'responseProfile', 'requestRecipe',
    'maxRequestBytes', 'maxResponseBytes', 'maxFinalBytes', 'maxTokens']);
  const recipe = fields(raw.requestRecipe, ['kind', 'thinking', 'temperature', 'topP']);
  check(raw.protocol === 'openai-chat-completions'
    && raw.responseProfile === 'vllm-0.31-final-v1' && raw.maxRequestBytes === 65536 && raw.maxResponseBytes === 65536
    && raw.maxFinalBytes === 16384 && raw.maxTokens === 4096 && recipe.kind === 'nemotron-3.5-vllm-text-v1'
    && recipe.thinking === 'off' && recipe.temperature === 0 && recipe.topP === 1, 'RAW_RECIPE');
  const rawConfig = resolveRawTextHttpConfig(raw as unknown as RawTextHttpConfig);
  const t = fields(c.tokenizer, ['pythonPath', 'pythonSha256', 'assetRoot', 'tokenizerSha256', 'templateSha256', 'runtime']);
  const tr = fields(t.runtime, ['python', 'tokenizers', 'jinja2', 'markupsafe']);
  for (const v of Object.values(tr)) check(typeof v === 'string' && /^\d+\.\d+\.\d+$/u.test(v), 'TOKENIZER_RUNTIME');
  check(t.tokenizerSha256 === TEACHER_TOKENIZER_ASSETS.tokenizerSha256
    && t.templateSha256 === TEACHER_TOKENIZER_ASSETS.templateSha256, 'TOKENIZER_ASSETS');
  const tokenizer: TokenizerConfig = { pythonPath: absolute(t.pythonPath), pythonSha256: hash(t.pythonSha256),
    assetRoot: absolute(t.assetRoot), ...TEACHER_TOKENIZER_ASSETS, runtime: tr as TokenizerConfig['runtime'] };
  const e = fields(c.embedding, ['pythonPath', 'pythonSha256', 'workerPath', 'workerSha256', 'modelDir', 'manifestPath', 'manifestSha256', 'device']);
  check(e.device === 'cpu', 'EMBEDDING_DEVICE');
  const embedding = { pythonPath: absolute(e.pythonPath), pythonSha256: hash(e.pythonSha256), workerPath: absolute(e.workerPath),
    workerSha256: hash(e.workerSha256), modelDir: absolute(e.modelDir), manifestPath: absolute(e.manifestPath),
    manifestSha256: hash(e.manifestSha256), device: 'cpu' as const };
  const b = fields(c.budget, Object.keys(BUDGET));
  for (const [key, value] of Object.entries(BUDGET)) check(b[key] === value, 'BUDGET');
  return freeze({ format: FORMAT, owner, source: { commit: s.commit }, runtime, inputs,
    raw: rawConfig, tokenizer, embedding, budget: { ...BUDGET }, ...optionalDiagnostics, ...optionalStructuredOutput, ...optionalProfile });
}

export function decodeFormationDialogues(input: readonly unknown[], profile?: FormationEvalProfile): readonly FormationDialogue[] {
  if (profile !== undefined) evalProfile(profile);
  const probe = profile === 'schema-probe-3';
  check(Array.isArray(input) && input.length === (probe ? 3 : 60), probe ? 'ROSTER_3' : 'ROSTER_60');
  const rows = input.map(value => {
    const d = fields(value, ['dialogueId', 'lang', 'date', 'turns']);
    check(LANGUAGES.includes(d.lang as string) && Array.isArray(d.turns) && d.turns.length >= 1, 'DIALOGUE');
    const turns = d.turns.map((value): FormationDialogue['turns'][number] => {
      const t = fields(value, ['lang', 'speaker', 'text']);
      check(LANGUAGES.includes(t.lang as string) && (t.speaker === 'partner' || t.speaker === 'her'), 'TURN');
      return { lang: t.lang as FormationDialogue['lang'], speaker: t.speaker, text: text(t.text) };
    });
    // Original prepare requires one zh/en/ja query of at most 256 units. No derived prompt or padding rows.
    if (probe) check(d.lang !== 'mixed' && turns.length === 1 && turns[0]!.lang === d.lang
      && turns[0]!.text.length <= 256, 'PROBE_QUERY');
    return { dialogueId: id(d.dialogueId), lang: d.lang as FormationDialogue['lang'], date: day(d.date), turns };
  });
  check(new Set(rows.map(row => row.dialogueId)).size === rows.length, 'DUPLICATE_DIALOGUE');
  return freeze(rows);
}
function publicMemory(value: unknown): FormationPublicMemory {
  const m = fields(value, MEMORY_KEYS);
  check(LANGUAGES.includes(m.lang as string) && ['fact', 'preference', 'plan', 'inference', 'self', 'episode'].includes(m.kind as string)
    && ['self_report', 'observation', 'inference'].includes(m.basis as string) && typeof m.revoked === 'boolean', 'MEMORY');
  const createdAt = text(m.createdAt, 64), validFrom = day(m.validFrom), validTo = m.validTo === null ? null : day(m.validTo);
  check(Number.isFinite(Date.parse(createdAt)) && (validTo === null || validTo >= validFrom), 'MEMORY_DATE');
  return { memoryId: id(m.memoryId), sourceEventId: id(m.sourceEventId), lang: m.lang as FormationPublicMemory['lang'],
    kind: m.kind as FormationPublicMemory['kind'], basis: m.basis as string, statement: text(m.statement), createdAt,
    validFrom, validTo, revoked: m.revoked };
}
/** Call only AFTER the original loader has checked the full prepared/input/report/vector chain. No q: data leaves here. */
export function projectFormationBank(recordsInput: readonly unknown[], sourceSha256: string, prepared: PreparedRetrieval,
  loaded: RetrievalVectorBank, encoder: FormationEncoderIdentity): FormationBank {
  const records = recordsInput.map(publicMemory), byId = new Map(records.map(row => [row.memoryId, row]));
  check(byId.size === records.length && prepared.pool === 'full' && prepared.sourceMemoryCount === records.length
    && prepared.inputs.memoriesSha256 === hash(sourceSha256), 'BANK_SOURCE_BINDING');
  check(loaded.modelManifestSha256 === encoder.manifestSha256 && loaded.workerSha256 === encoder.workerSha256, 'BANK_ENCODER_BINDING');
  const live = records.filter(row => !row.revoked), revoked = records.filter(row => row.revoked).map(row => row.memoryId).sort();
  check(canonical([...prepared.revokedIds].sort()) === canonical(revoked) && prepared.memories.length === live.length, 'BANK_MEMBERSHIP');
  const preparedIds = new Set<string>();
  for (const memory of prepared.memories) {
    const original = byId.get(memory.memoryId);
    check(original && !original.revoked && !preparedIds.has(memory.memoryId)
      && MEMORY_KEYS.every(key => Reflect.get(original, key) === Reflect.get(memory, key)), 'BANK_METADATA_BINDING');
    preparedIds.add(memory.memoryId);
  }
  const embeddings = live.map(memory => {
    const embedding = loaded.vectors.get('m:' + memory.memoryId);
    check(embedding && embedding.length === 384 && embedding.every(Number.isFinite)
      && Math.abs(Math.hypot(...embedding) - 1) <= 1e-4, 'BANK_VECTOR_BINDING');
    return { memoryId: memory.memoryId, embedding: [...embedding] };
  });
  return freeze({ sourceSha256, records, encoder: { ...encoder }, embeddings });
}

function samePath(a: string, b: string): boolean {
  return process.platform === 'win32' ? resolve(a).toLowerCase() === resolve(b).toLowerCase() : resolve(a) === resolve(b);
}
function existing(path: string, directory = false, external = false): string {
  path = absolute(path);
  check(samePath(path, realpathSync(path)), 'LINK_PATH');
  for (let part = path; ; part = dirname(part)) {
    check(!lstatSync(part).isSymbolicLink(), 'LINK_PATH'); if (dirname(part) === part) break;
  }
  check(directory ? statSync(path).isDirectory() : statSync(path).isFile(), 'PATH_KIND');
  if (external) {
    const remainder = relative(ROOT, path);
    check(remainder.startsWith('..' + sep) || isAbsolute(remainder), 'EXTERNAL_PATH');
    check(!path.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part))
      && (process.platform !== 'win32' || /^D:[/\\]/iu.test(path)), 'EXTERNAL_PATH');
  }
  return path;
}
function bytes(path: string, maximum: number, external = false): Buffer {
  existing(path, false, external); check(statSync(path).size <= maximum, 'FILE_SIZE');
  const data = readFileSync(path); check(data.length <= maximum, 'FILE_SIZE'); return data;
}
function pinned(p: FilePin, maximum: number, external = true): Buffer {
  const data = bytes(p.path, maximum, external); verifyFormationPinnedBytes(data, p.sha256); return data;
}
function interpreterPin(path: string, expected: string): void {
  // Preserve the owner's venv executable path for spawn. Its final executable bytes, not a no-symlink policy, are pinned.
  const target = realpathSync(absolute(path));
  check(statSync(target).isFile() && statSync(target).size <= 128 * 1024 * 1024, 'PYTHON_FILE');
  const data = readFileSync(target); check(data.length <= 128 * 1024 * 1024, 'PYTHON_FILE');
  verifyFormationPinnedBytes(data, expected);
}
function lines(data: Uint8Array): readonly unknown[] {
  const rows = new TextDecoder('utf-8', { fatal: true }).decode(data).split('\n');
  if (rows.at(-1) === '') rows.pop();
  check(rows.length > 0 && rows.length <= 10000 && rows.every(row => row.trim().length > 0), 'JSONL');
  return rows.map(row => json(Buffer.from(row, 'utf8')));
}
function encoderFor(c: FormationEvalConfig): FormationEncoderIdentity {
  return freeze({ modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
    manifestSha256: c.embedding.manifestSha256, workerSha256: c.embedding.workerSha256, dimension: 384, maxLength: 512,
    queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' });
}
/** Additional profile coverage AFTER the original prepare/E5 loader; never a substitute for its provenance checks. */
export function verifyFormationEvalCoverage(profile: FormationEvalProfile | undefined, dialogues: readonly FormationDialogue[],
  records: readonly unknown[], prepared: PreparedRetrieval, receipt: Readonly<Record<string, unknown>>, loaded: RetrievalVectorBank): void {
  if (profile === undefined) {
    check(records.length === 2093 && prepared.memories.length === 2033 && prepared.revokedIds.length === 60
      && prepared.queries.length === 300 && loaded.vectors.size === 2333
      && receipt.sourceMemories === 2093 && receipt.revoked === 60 && receipt.eligibleMemories === 2033
      && receipt.queries === 300 && receipt.embeddingRows === 2333
      && canonical(receipt.inputs) === canonical(prepared.inputs) && receipt.snapshotAsOfMs === prepared.snapshotAsOfMs, 'FORMAL_BANK_COVERAGE');
    return;
  }
  evalProfile(profile);
  const current = records.map(publicMemory);
  check(dialogues.length === 3 && current.length === 2 && new Set(current.map(m => m.memoryId)).size === 2
    && current.every(m => !m.revoked && m.validTo === null) && prepared.sourceMemoryCount === 2
    && prepared.memories.length === 2 && prepared.revokedIds.length === 0 && prepared.queries.length === 3
    && loaded.vectors.size === 5 && current.every(m => loaded.vectors.has('m:' + m.memoryId))
    && dialogues.every(d => loaded.vectors.has('q:' + d.dialogueId))
    && receipt.sourceMemories === 2 && receipt.revoked === 0 && receipt.eligibleMemories === 2
    && receipt.queries === 3 && receipt.embeddingRows === 5
    && canonical(receipt.inputs) === canonical(prepared.inputs) && receipt.snapshotAsOfMs === prepared.snapshotAsOfMs, 'PROBE_BANK_COVERAGE');
  const queries = dialogues.map(d => ({ queryId: d.dialogueId, lang: d.lang, text: d.turns[0]!.text, asOf: d.date }));
  check(canonical(prepared.queries) === canonical(queries), 'PROBE_QUERY_BINDING');
}
function loadInputs(c: FormationEvalConfig): { dialogues: readonly FormationDialogue[]; bank: FormationBank } {
  const dialogues = decodeFormationDialogues(lines(pinned(c.inputs.dialogues, 4 * 1024 * 1024)), c.profile);
  const records = lines(pinned(c.inputs.memories, 16 * 1024 * 1024));
  const prepared = json(pinned(c.inputs.prepared, 16 * 1024 * 1024)) as PreparedRetrieval;
  const receipt = fields(json(pinned(c.inputs.prepareResult, 1024 * 1024)), ['status', 'phase', 'pool', 'inputs',
    'snapshotAsOfMs', 'sourceMemories', 'revoked', 'eligibleMemories', 'queries', 'embeddingRows', 'validityFeature', 'files']);
  const receiptFiles = fields(receipt.files, ['prepared.json', 'embedding-input.jsonl']);
  check(samePath(dirname(c.inputs.prepared.path), dirname(c.inputs.prepareResult.path))
    && receipt.status === 'complete' && receipt.phase === 'prepare' && receipt.pool === 'full'
    && receiptFiles['prepared.json'] === c.inputs.prepared.sha256, 'PREPARE_RECEIPT');
  const vectorManifest = json(pinned(c.inputs.vectorManifest, 1024 * 1024)) as Record<string, unknown>;
  check(vectorManifest !== null && typeof vectorManifest === 'object'
    && vectorManifest.inputSha256 === hash(receiptFiles['embedding-input.jsonl']), 'PREPARE_VECTOR_INPUT_BINDING');
  // The original loader validates the entire unmodified prepared object, including every query row.
  // Only after that verification do we project original live m: vectors; q: rows are never formation inputs.
  const loaded = loadRetrievalVectorBank(prepared, c.inputs.vectorManifest.path, c.inputs.vectorManifest.sha256);
  verifyFormationEvalCoverage(c.profile, dialogues, records, prepared, receipt, loaded);
  return { dialogues, bank: projectFormationBank(records, c.inputs.memories.sha256, prepared, loaded, encoderFor(c)) };
}
function verifyRuntime(c: FormationEvalConfig): void {
  check(c.runtime.node === process.versions.node && c.runtime.platform === process.platform && c.runtime.arch === process.arch, 'RUNTIME_BINDING');
  const temporary = ['TEMP', 'TMP', 'TMPDIR'].map(name => existing(text(process.env[name]), true, true));
  check(temporary.every(path => samePath(path, temporary[0]!)), 'TEMP_BINDING');
  const git = (args: string[]): string => {
    const child = spawnSync('git', ['--no-optional-locks', '-c', 'core.fsmonitor=false', ...args],
      { cwd: ROOT, encoding: 'utf8', timeout: 15000, maxBuffer: 1024 * 1024, windowsHide: true,
        env: { ...process.env, TEMP: temporary[0]!, TMP: temporary[0]!, TMPDIR: temporary[0]! } });
    check(!child.error && child.status === 0 && child.signal === null, 'SOURCE_GIT'); return child.stdout.trim();
  };
  check(samePath(git(['rev-parse', '--show-toplevel']), ROOT) && git(['rev-parse', 'HEAD']) === c.source.commit
    && git(['status', '--porcelain=v1', '--untracked-files=normal']) === '', 'SOURCE_NOT_PINNED_CLEAN');
  git(['ls-files', '--error-unmatch', 'scripts/memory-formation-eval.ts', 'src/memory-formation.ts']);
  check(samePath(c.embedding.workerPath, join(ROOT, 'scripts/memory-embedding-worker.py')), 'WORKER_BINDING');
  pinned({ path: c.embedding.workerPath, sha256: c.embedding.workerSha256 }, 1024 * 1024, false);
  interpreterPin(c.embedding.pythonPath, c.embedding.pythonSha256);
  interpreterPin(c.tokenizer.pythonPath, c.tokenizer.pythonSha256);
  pinned({ path: c.embedding.manifestPath, sha256: c.embedding.manifestSha256 }, 65536);
  existing(c.embedding.modelDir, true, true); existing(c.tokenizer.assetRoot, true, true);
  pinned({ path: join(c.tokenizer.assetRoot, 'tokenizer.json'), sha256: c.tokenizer.tokenizerSha256 }, 33554432);
  pinned({ path: join(c.tokenizer.assetRoot, 'chat_template.jinja'), sha256: c.tokenizer.templateSha256 }, 65536);
}

// Private prompt-only glue follows workers/corpus/tokenizer.py; it does not import its single-user training contract.
// It receives the exact original system/user messages, not payload text or reconstructed training examples.
const PROMPT_COUNTER = String.raw`
import hashlib, importlib.metadata, json, os, platform, socket, sys
from pathlib import Path
def require(value):
    if not value: raise ValueError()
def blocked(*args, **kwargs): raise ValueError()
def pairs(entries):
    result = {}
    for key, value in entries:
        require(key not in result)
        result[key] = value
    return result
def asset(root, name, expected, maximum):
    path = root / name
    require(path.is_file() and not path.is_symlink())
    info = path.stat()
    require(info.st_nlink == 1 and 0 < info.st_size <= maximum)
    data = path.read_bytes()
    require(len(data) == info.st_size and hashlib.sha256(data).hexdigest() == expected)
    return data
try:
    raw = sys.stdin.buffer.read(262145)
    require(0 < len(raw) <= 262144)
    request = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs)
    require(set(request) == {'profile', 'messages', 'kwargs'})
    profile = request['profile']
    require(set(profile) == {'assetRoot', 'tokenizerSha256', 'templateSha256', 'runtime'})
    runtime = profile['runtime']
    require(set(runtime) == {'python', 'tokenizers', 'jinja2', 'markupsafe'})
    require(platform.python_version() == runtime['python'])
    for name in ['tokenizers', 'jinja2', 'markupsafe']:
        require(importlib.metadata.version(name) == runtime[name])
    root = Path(profile['assetRoot'])
    require(root.is_absolute() and root.is_dir() and os.path.normcase(str(root.resolve())) == os.path.normcase(str(root)))
    for part in [root, *root.parents]: require(not part.is_symlink())
    tokenizer_bytes = asset(root, 'tokenizer.json', profile['tokenizerSha256'], 33554432)
    template_bytes = asset(root, 'chat_template.jinja', profile['templateSha256'], 65536)
    messages = request['messages']
    require(type(messages) is list and 1 <= len(messages) <= 64)
    for message in messages:
        require(type(message) is dict and set(message) == {'role', 'content'})
        require(message['role'] in ('system', 'user') and type(message['content']) is str and len(message['content']) > 0)
    require(request['kwargs'] == {'enable_thinking': False, 'medium_effort': False})
    socket.socket.connect = blocked
    socket.create_connection = blocked
    from tokenizers import Tokenizer
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode('utf-8'))
    require(tokenizer.truncation is None and tokenizer.padding is None)
    environment = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    environment.globals['raise_exception'] = blocked
    template = environment.from_string(template_bytes.decode('utf-8'))
    prompt = template.render(messages=messages, add_generation_prompt=True, truncate_history_thinking=False,
                             tools=[], **request['kwargs'])
    rendered = prompt.encode('utf-8')
    require(0 < len(rendered) <= 131072)
    count = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
    require(0 < count <= 65536)
    print(json.dumps({'promptTokens': count, 'requestSha256': hashlib.sha256(raw).hexdigest(),
                      'renderedSha256': hashlib.sha256(rendered).hexdigest()}))
except Exception:
    print('{"failure":"PROMPT_COUNT_FAILED"}')
    sys.exit(1)
`;
function promptCounter(c: TokenizerConfig, temporary: string): (messages: readonly RawTextMessage[]) => number {
  const cache = new Map<string, number>();
  const environment: NodeJS.ProcessEnv = { HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', TOKENIZERS_PARALLELISM: 'false',
    PYTHONDONTWRITEBYTECODE: '1', TEMP: temporary, TMP: temporary, TMPDIR: temporary };
  for (const name of ['SystemRoot', 'WINDIR', 'PATH']) if (process.env[name] !== undefined) environment[name] = process.env[name];
  return messages => {
    const input = JSON.stringify({ profile: { assetRoot: c.assetRoot, tokenizerSha256: c.tokenizerSha256,
      templateSha256: c.templateSha256, runtime: c.runtime }, messages,
      kwargs: { enable_thinking: false, medium_effort: false } });
    check(Buffer.byteLength(input, 'utf8') <= 262144, 'TOKENIZER_INPUT');
    const key = sha(input), cached = cache.get(key); if (cached !== undefined) return cached;
    const child = spawnSync(c.pythonPath, ['-I', '-B', '-c', PROMPT_COUNTER], { input, encoding: null, windowsHide: true,
      timeout: BUDGET.tokenizerTimeoutMs, killSignal: 'SIGKILL', maxBuffer: 4096, env: environment });
    check(!child.error && child.status === 0 && child.signal === null && child.stderr?.length === 0, 'TOKENIZER_PROCESS');
    const result = fields(json(child.stdout), ['promptTokens', 'requestSha256', 'renderedSha256']);
    check(result.requestSha256 === key && Number.isSafeInteger(result.promptTokens)
      && (result.promptTokens as number) > 0 && (result.promptTokens as number) <= 65536, 'TOKENIZER_RESULT');
    hash(result.renderedSha256);
    if (cache.size === 256) cache.delete(cache.keys().next().value!);
    cache.set(key, result.promptTokens as number); return result.promptTokens as number;
  };
}

type Usage = Readonly<{ rawInvocations: number | null; postInvocations: number | null; encodeInvocations: number | null;
  provider: Readonly<{ qualification: 'PROVIDER_REPORTED_UNVERIFIED'; promptTokens: number | null;
    completionTokens: number | null; totalTokens: number | null }> }>;
export type FormationEvalOutcome = Readonly<{
  dialogueId: string; status: 'COMPLETE' | 'INCOMPLETE' | 'UNKNOWN' | 'NOT_RUN'; reason: string | null;
  predictionMeaning: 'CORE_PUBLIC_OUTPUT' | 'SCORER_ZERO_PREDICTION_PLACEHOLDER';
  result: FormationResult | null; elapsedMs: number | null;
  localFormSettlement: 'OBSERVED' | 'PENDING' | 'NOT_STARTED' | 'UNAVAILABLE';
  remoteModelStopped: 'NOT_PROVEN'; usage: Usage;
  diagnostics?: readonly FormationDiagnostic[];
}>;
const sumNullable = (values: readonly (number | null)[]): number | null =>
  values.some(value => value === null) ? null : (values as readonly number[]).reduce((sum, value) => sum + value, 0);
function usage(result: FormationResult | null): Usage {
  const receipts = result?.receipts;
  const calls = receipts?.calls;
  const bound = receipts !== undefined && calls !== undefined && calls.length === receipts.rawInvocations
    && calls.every(call => call.raw !== null);
  const posts = bound ? calls!.filter(call => call.raw!.postInvocationCount === 1) : null;
  const provider = (field: 'promptTokens' | 'completionTokens' | 'totalTokens'): number | null =>
    posts === null ? null : sumNullable(posts.map(call => call.raw!.diagnostic?.[field] ?? null));
  return { rawInvocations: receipts?.rawInvocations ?? null, encodeInvocations: receipts?.encodeInvocations ?? null,
    postInvocations: posts?.length ?? null, provider: { qualification: 'PROVIDER_REPORTED_UNVERIFIED',
      promptTokens: provider('promptTokens'), completionTokens: provider('completionTokens'), totalTokens: provider('totalTokens') } };
}
function totals(outcomes: readonly FormationEvalOutcome[]) {
  const attempted = outcomes.filter(row => row.status !== 'NOT_RUN');
  return { rawInvocations: sumNullable(attempted.map(row => row.usage.rawInvocations)),
    postInvocations: sumNullable(attempted.map(row => row.usage.postInvocations)),
    encodeInvocations: sumNullable(attempted.map(row => row.usage.encodeInvocations)),
    provider: { qualification: 'PROVIDER_REPORTED_UNVERIFIED',
      promptTokens: sumNullable(attempted.map(row => row.usage.provider.promptTokens)),
      completionTokens: sumNullable(attempted.map(row => row.usage.provider.completionTokens)),
      totalTokens: sumNullable(attempted.map(row => row.usage.provider.totalTokens)) },
    missingReceipts: attempted.filter(row => row.result === null).length };
}
type RosterInput = Readonly<{ ownerRunId: string; dialogues: readonly FormationDialogue[]; bank: FormationBank; rawConfig: RawTextHttpConfig;
  diagnostics?: FormationEvalConfig['diagnostics']; structuredOutput?: FormationStructuredOutput; profile?: FormationEvalProfile }>;
type RosterPorts = Readonly<{ raw: RawTextHttpDiagnosticHandle; embedding: MemoryFormationConfig['embedding'];
  countPromptTokens: MemoryFormationConfig['budget']['countPromptTokens']; signal?: AbortSignal;
  saveProgress?: (progress: FormationProgress) => void }>;
type FormationProgress = Readonly<{ predictions: readonly FormationOutput[]; outcomes: readonly FormationEvalOutcome[] }>;
/** Trusted in-process synthetic seams only. The CLI never accepts or selects replacement factories, providers or clocks. */
type ConsumerTestPorts = Readonly<{ createFormation?: typeof createMemoryFormation; now?: () => number;
  dialogueTimeoutMs?: number; settlementObservationMs?: number }>;
// Keep the actual form tasks alive beyond a public timeout. No timer or late result rewrites a sealed outcome.
const pendingForms = new Set<Promise<FormationResult>>();
function notRun(dialogueId: string, reason: string): FormationEvalOutcome {
  return { dialogueId, status: 'NOT_RUN', reason, predictionMeaning: 'SCORER_ZERO_PREDICTION_PLACEHOLDER',
    result: null, elapsedMs: null, localFormSettlement: 'NOT_STARTED', remoteModelStopped: 'NOT_PROVEN', usage: usage(null) };
}
function initialProgress(dialogues: readonly FormationDialogue[]): FormationProgress {
  return { predictions: dialogues.map(row => ({ dialogueId: row.dialogueId, memories: [] })),
    outcomes: dialogues.map(row => notRun(row.dialogueId, 'NOT_STARTED')) };
}
export async function evaluateFormationRoster(input: RosterInput, ports: RosterPorts, testPorts: ConsumerTestPorts = {}) {
  const profile = Object.hasOwn(input, 'profile') ? evalProfile(input.profile) : undefined;
  probeModes(profile, input.structuredOutput, input.diagnostics);
  const optionalStructuredOutput = Object.hasOwn(input, 'structuredOutput')
    ? { structuredOutput: structuredOutputMode(input.structuredOutput) } : {};
  const diagnosticsEnabled = Object.hasOwn(input, 'diagnostics') && diagnosticMode(input.diagnostics) === 'synthetic-eval-v1';
  const dialogues = decodeFormationDialogues(input.dialogues, profile), bank = freeze(input.bank);
  if (profile !== undefined) check(bank.records.length === 2 && bank.embeddings.length === 2
    && new Set(bank.records.map(m => m.memoryId)).size === 2 && bank.records.every(m => !m.revoked && m.validTo === null)
    && new Set(bank.embeddings.map(e => e.memoryId)).size === 2
    && bank.embeddings.every(e => bank.records.some(m => m.memoryId === e.memoryId)), 'PROBE_BANK_COVERAGE');
  const factory = testPorts.createFormation ?? createMemoryFormation, now = testPorts.now ?? (() => performance.now());
  const timeoutMs = testPorts.dialogueTimeoutMs ?? BUDGET.dialogueTimeoutMs;
  const observeMs = testPorts.settlementObservationMs ?? BUDGET.settlementObservationMs;
  check(Number.isSafeInteger(timeoutMs) && timeoutMs > 0 && timeoutMs <= BUDGET.dialogueTimeoutMs
    && Number.isSafeInteger(observeMs) && observeMs >= 0 && observeMs <= BUDGET.settlementObservationMs, 'TIMEOUT');
  id(input.ownerRunId);
  const initial = initialProgress(dialogues), predictions = [...initial.predictions], outcomes = [...initial.outcomes];
  const persist = (): void => { ports.saveProgress?.(freeze({ predictions: [...predictions], outcomes: [...outcomes] })); };
  persist();
  let stopped: string | null = null;
  for (const [index, dialogue] of dialogues.entries()) {
    // This is the original port's local diagnostic, never a backend-stop receipt or a replacement core result.
    if (ports.raw.snapshot()?.settled === false) stopped ??= 'RAW_PHYSICAL_PENDING';
    if (stopped !== null || ports.signal?.aborted) {
      stopped ??= 'CANCELLED';
      outcomes[index] = notRun(dialogue.dialogueId, stopped);
      continue;
    }
    // Preserve the full denominator before entry. A crash here leaves uncertainty, never a replay permission.
    outcomes[index] = { ...notRun(dialogue.dialogueId, 'IN_FLIGHT'), status: 'UNKNOWN', localFormSettlement: 'UNAVAILABLE' };
    persist(); // A failed result write throws before any new core/provider invocation.
    const started = now(), deadline = started + timeoutMs, controller = new AbortController();
    const signal = ports.signal === undefined ? controller.signal : AbortSignal.any([controller.signal, ports.signal]);
    let timedOut = false;
    const live = (): boolean => {
      if (now() >= deadline) { timedOut = true; controller.abort(); }
      return !signal.aborted;
    };
    const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
    let observedResult: FormationResult | null = null, settled = false, rejected = false;
    let original: Promise<FormationResult> | null = null;
    let stopListener: (() => void) | null = null;
    const diagnostics: FormationDiagnostic[] = [];
    let acceptingDiagnostics = true, diagnosticFailure: { error: unknown } | null = null;
    const onDiagnostic = (event: FormationDiagnostic): void => {
      try {
        check(acceptingDiagnostics && live(), 'DIAGNOSTIC_LATE');
        check(diagnostics.length < 4, 'DIAGNOSTIC_LIMIT');
        diagnostics.push(freeze({ ...event, call: { ...event.call } }));
        outcomes[index] = { ...outcomes[index]!, diagnostics: [...diagnostics] };
        persist(); // UNKNOWN + the complete denominator precede every diagnostic write.
        check(live(), 'DEADLINE'); // Synchronous persistence can cross the deadline too.
      } catch (error) {
        diagnosticFailure ??= { error }; controller.abort(); throw error;
      }
    };
    try {
      const core = factory({ rawText: ports.raw.port, rawConfig: input.rawConfig, bank, encoder: bank.encoder, ...optionalStructuredOutput,
        embedding: ports.embedding, budget: { contextTokens: BUDGET.contextTokens,
          countPromptTokens(messages) {
            check(live(), 'DEADLINE');
            try { return ports.countPromptTokens(messages); }
            finally { live(); } // A synchronous tokenizer can outlive the JS timer; retire before the original send gate.
          } }, validateBeforeSend: () => live(), ...(diagnosticsEnabled ? { onDiagnostic } : {}) });
      original = core.form({ dialogue, requestId: 'memform-' + sha(JSON.stringify([input.ownerRunId, dialogue.dialogueId])), signal });
      pendingForms.add(original);
      const task = original;
      const observed = task.then(result => { observedResult = result; settled = true; pendingForms.delete(task); },
        () => { rejected = true; settled = true; pendingForms.delete(task); });
      const stoppedPromise = new Promise<void>(done => {
        stopListener = () => done();
        signal.addEventListener('abort', stopListener, { once: true });
        if (signal.aborted) stopListener();
      });
      await Promise.race([observed, stoppedPromise]);
      if (!settled) {
        controller.abort();
        let observationTimer: ReturnType<typeof setTimeout> | undefined;
        try { await Promise.race([observed, new Promise<void>(done => { observationTimer = setTimeout(done, observeMs); })]); }
        finally { if (observationTimer !== undefined) clearTimeout(observationTimer); }
      }
      live();
    } catch { rejected = true; controller.abort(); }
    finally {
      acceptingDiagnostics = false;
      clearTimeout(timer);
      if (stopListener !== null) signal.removeEventListener('abort', stopListener);
    }
    // Do not retry a failed diagnostic write, even to replace UNKNOWN with the now-observed result.
    // The original task remains owned by pendingForms if bounded settlement observation timed out.
    const failedDiagnostic = diagnosticFailure as { error: unknown } | null;
    if (failedDiagnostic !== null) throw failedDiagnostic.error;
    // A task can remain pending here. Its original observer continues owning rejection/settlement, without retry or promotion.
    const result = observedResult as FormationResult | null;
    const elapsedMs = Math.max(0, now() - started);
    const rawPending = ports.raw.snapshot()?.settled === false;
    const complete = settled && !rejected && !signal.aborted && !rawPending && result?.status === 'COMPLETE'
      && result.output.dialogueId === dialogue.dialogueId;
    let status: FormationEvalOutcome['status'], reason: string | null;
    if (complete) { status = 'COMPLETE'; reason = null; }
    else if (settled && !rejected && !signal.aborted && !rawPending && result?.status === 'INCOMPLETE') {
      status = 'INCOMPLETE'; reason = result.reason;
    } else {
      status = 'UNKNOWN'; reason = timedOut ? 'DEADLINE' : signal.aborted ? 'CANCELLED' : rawPending ? 'RAW_PHYSICAL_PENDING'
        : !settled && original !== null ? 'PHYSICAL_PENDING' : 'RESULT_UNAVAILABLE_OR_UNBOUND';
      stopped = reason; // UNKNOWN is never retried, even after a late local settlement.
    }
    predictions[index] = complete && result?.status === 'COMPLETE' ? result.output : { dialogueId: dialogue.dialogueId, memories: [] };
    outcomes[index] = { dialogueId: dialogue.dialogueId, status, reason,
      predictionMeaning: complete ? 'CORE_PUBLIC_OUTPUT' : 'SCORER_ZERO_PREDICTION_PLACEHOLDER',
      result, elapsedMs, localFormSettlement: settled ? 'OBSERVED' : original !== null ? 'PENDING' : 'UNAVAILABLE',
      remoteModelStopped: 'NOT_PROVEN', usage: usage(result), ...(diagnosticsEnabled ? { diagnostics: [...diagnostics] } : {}) };
    persist(); // Finished original results survive a later case failure. No next case can pass a failed write.
  }
  persist();
  return freeze({ status: outcomes.every(row => row.status === 'COMPLETE') ? 'COMPLETE' as const : 'PARTIAL' as const,
    denominator: dialogues.length, complete: outcomes.filter(row => row.status === 'COMPLETE').length,
    predictions, outcomes, totals: totals(outcomes) });
}

function save(path: string, value: unknown): void { writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx' }); }
function saveLines(path: string, rows: readonly unknown[]): void {
  writeFileSync(path, rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
}
function replaceProgress(output: string, progress: FormationProgress): void {
  // Outcomes are authoritative for status and also contain the original public output. Each file is replaced atomically.
  for (const [name, rows] of [['outcomes.jsonl', progress.outcomes], ['predictions.jsonl', progress.predictions]] as const) {
    const next = join(output, 'tmp', name + '.next'), fd = openSync(next, 'wx');
    try { writeFileSync(fd, rows.map(row => JSON.stringify(row)).join('\n') + '\n'); fsyncSync(fd); }
    finally { closeSync(fd); }
    renameSync(next, join(output, name));
  }
}
/** Production entry point: explicit local configuration, original loaders/ports/core, no fallback or restart. */
export async function runMemoryFormationEval(argv: readonly string[]): Promise<number> {
  let output: string | null = null;
  let loaded: ReturnType<typeof loadInputs> | null = null;
  let evaluated: Awaited<ReturnType<typeof evaluateFormationRoster>> | null = null, evaluationEntered = false;
  let latestProgress: FormationProgress | null = null;
  const shutdown = new AbortController(), cancel = (): void => { shutdown.abort(); };
  try {
    check(argv.length === 4 && argv[0] === '--config' && argv[2] === '--out-dir', 'ARGUMENTS');
    const configBytes = bytes(absolute(argv[1]), 65536, true), config = decodeFormationEvalConfig(json(configBytes));
    const requested = absolute(argv[3]); existing(dirname(requested), true, true);
    check(!existsSync(requested), 'OUTPUT_EXISTS');
    verifyRuntime(config);
    loaded = loadInputs(config);
    mkdirSync(requested); output = requested;
    save(join(output, 'INDEX.json'), { format: 'memory-formation-eval-index-v1', owner: config.owner,
      qualification: QUALIFICATION, rawConfig: config.raw, sourceCommit: config.source.commit, sourceGate: 'CLEAN_GIT_HEAD_VERIFIED',
      consumerSha256: sha(bytes(fileURLToPath(import.meta.url), 2 * 1024 * 1024)),
      coreSha256: sha(bytes(join(ROOT, 'src/memory-formation.ts'), 2 * 1024 * 1024)), promptCounterSha256: sha(PROMPT_COUNTER),
      configSha256: sha(configBytes), inputs: config.inputs, runtime: config.runtime, tokenizer: config.tokenizer,
      encoder: loaded.bank.encoder, budget: config.budget,
      ...(config.diagnostics === undefined ? {} : { diagnostics: config.diagnostics }),
      ...(config.structuredOutput === undefined ? {} : { structuredOutput: config.structuredOutput }),
      ...(config.profile === undefined ? {} : { profile: config.profile }),
      ceilingsNotActualUsage: config.profile === 'schema-probe-3'
        ? { dialogues: 3, rawInvocations: 9, queryEncodeInvocations: 48 }
        : { dialogues: 60, rawInvocations: 180, queryEncodeInvocations: 960 },
      roster: loaded.dialogues.map(row => row.dialogueId), rosterSha256: sha(canonical(loaded.dialogues.map(row => row.dialogueId))),
      bank: { records: loaded.bank.records.length, liveVectors: loaded.bank.embeddings.length, sourceSha256: loaded.bank.sourceSha256 },
      startedAt: new Date().toISOString(), scope: 'SEMANTIC_CANDIDATES_NO_STORE_WRITE_OR_MODEL_AUTHENTICATION',
      outputs: ['predictions.jsonl', 'outcomes.jsonl', 'result.json'], embeddingEvidence: 'embedding', temporary: 'tmp',
      resume: 'FORBIDDEN_NO_AUTOMATIC_REPLAY' });
    const temporary = join(output, 'tmp'), evidenceRoot = join(output, 'embedding'); mkdirSync(temporary); mkdirSync(evidenceRoot);
    latestProgress = initialProgress(loaded.dialogues);
    replaceProgress(output, latestProgress); // The full NOT_RUN roster exists before constructors can reject the environment.
    const apiKey = process.env.MEMORY_FORMATION_EVAL_API_KEY;
    const raw = createRawTextHttpPortWithDiagnostics(config.raw, apiKey === undefined ? {} : { apiKey });
    const embedding = createLocalMemoryEmbedding({ pythonPath: config.embedding.pythonPath, workerPath: config.embedding.workerPath,
      modelDir: config.embedding.modelDir, manifestPath: config.embedding.manifestPath, manifestSha256: config.embedding.manifestSha256,
      device: 'cpu', evidenceRoot });
    process.once('SIGINT', cancel); process.once('SIGTERM', cancel);
    evaluationEntered = true;
    evaluated = await evaluateFormationRoster({ ownerRunId: config.owner.ownerRunId, dialogues: loaded.dialogues,
      bank: loaded.bank, rawConfig: config.raw, ...(config.diagnostics === undefined ? {} : { diagnostics: config.diagnostics }),
      ...(config.structuredOutput === undefined ? {} : { structuredOutput: config.structuredOutput }),
      ...(config.profile === undefined ? {} : { profile: config.profile }) }, { raw, embedding, countPromptTokens: promptCounter(config.tokenizer, temporary), signal: shutdown.signal,
      saveProgress(progress) { latestProgress = progress; replaceProgress(output!, progress); } });
    save(join(output, 'result.json'), { format: 'memory-formation-eval-result-v1', status: evaluated.status,
      denominator: evaluated.denominator, complete: evaluated.complete, totals: evaluated.totals,
      files: { 'predictions.jsonl': sha(bytes(join(output, 'predictions.jsonl'), 32 * 1024 * 1024)),
        'outcomes.jsonl': sha(bytes(join(output, 'outcomes.jsonl'), 64 * 1024 * 1024)) },
      remoteModelStopped: 'NOT_PROVEN', predictionPlaceholders: 'NONCOMPLETE_ROWS_ARE_SCORER_ZERO_PREDICTIONS_NOT_MODEL_DECISIONS' });
    return evaluated.status === 'COMPLETE' ? 0 : 2;
  } catch (error) {
    const code = error instanceof EvalError ? error.message : 'MEMFORM_EVAL_FAILED';
    if (output !== null && loaded !== null) try {
      // A setup failure starts no cases. An unexpected error after entry cannot justify inventing which calls ran.
      const fallback = loaded.dialogues.map(dialogue => ({ dialogueId: dialogue.dialogueId,
        status: evaluationEntered ? 'UNKNOWN' as const : 'NOT_RUN' as const, reason: code,
        predictionMeaning: 'SCORER_ZERO_PREDICTION_PLACEHOLDER' as const, result: null, elapsedMs: null,
        localFormSettlement: evaluationEntered ? 'UNAVAILABLE' as const : 'NOT_STARTED' as const,
        remoteModelStopped: 'NOT_PROVEN' as const, usage: usage(null) }));
      if (!existsSync(join(output, 'predictions.jsonl'))) saveLines(join(output, 'predictions.jsonl'), latestProgress?.predictions ?? evaluated?.predictions
        ?? loaded.dialogues.map(dialogue => ({ dialogueId: dialogue.dialogueId, memories: [] })));
      if (!existsSync(join(output, 'outcomes.jsonl'))) saveLines(join(output, 'outcomes.jsonl'), latestProgress?.outcomes ?? evaluated?.outcomes ?? fallback);
      save(join(output, 'result.json'), { format: 'memory-formation-eval-result-v1', status: 'PARTIAL', denominator: loaded.dialogues.length,
        code, result: 'UNAVAILABLE', resume: 'FORBIDDEN_NO_AUTOMATIC_REPLAY' });
    } catch { /* Preserve any partial writes and the original failure; no replacement run. */ }
    process.stderr.write(code + '\n'); return 2;
  } finally { process.removeListener('SIGINT', cancel); process.removeListener('SIGTERM', cancel); }
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) process.exitCode = await runMemoryFormationEval(process.argv.slice(2));
