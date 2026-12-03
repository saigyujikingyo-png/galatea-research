import { spawn } from 'node:child_process';
import type { ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, parse, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import type { SourceRef } from './contracts.ts';
import { CoreError, refs, text } from './validation.ts';

/** Structurally matches the native cognitive cycle's explicit embedding port. */
export type LocalMemoryEmbeddingRequest = Readonly<{
  requestId: string; query: string;
  candidates: readonly Readonly<{ ref: Readonly<SourceRef>; text: string }>[];
  signal: AbortSignal; validateBeforeSend(): boolean;
}>;
export type LocalMemoryEmbeddingResult = Readonly<{
  query: readonly number[];
  candidates: readonly Readonly<{ ref: Readonly<SourceRef>; embedding: readonly number[] }>[];
}>;
export type LocalMemoryEmbeddingConfig = Readonly<{
  pythonPath: string; workerPath: string; modelDir: string; manifestPath: string; manifestSha256: string;
  device: 'cpu' | `cuda:${number}`;
  /** Existing, explicitly supplied external evidence directory; D: on Windows. */
  evidenceRoot: string;
  /** The frozen evaluation reader can request its replay files. Live calls use pipes for source text and vectors. */
  evidenceMode?: 'runtime' | 'evaluation-replay';
}>;

const MODEL_ID = 'intfloat/multilingual-e5-small';
const MODEL_REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3';
const SOURCE_ROOT = fileURLToPath(new URL('../', import.meta.url));
const DIMENSION = 384, MAX_TEXT_BYTES = 32768;
const abortGetter = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;
const addListener = EventTarget.prototype.addEventListener, removeListener = EventTarget.prototype.removeEventListener;
const aborted = (signal: AbortSignal): boolean => Reflect.apply(abortGetter, signal, []) as boolean;
const error = (code: string): CoreError => new CoreError('LOCAL_MEMORY_EMBEDDING_' + code);
const hash = (data: string | Buffer): string => createHash('sha256').update(data).digest('hex');
function requireValue(condition: unknown, code: string): asserts condition { if (!condition) throw error(code); }
function boundedFile(path: string, maximum: number): Buffer {
  requireValue(statSync(path).isFile() && statSync(path).size <= maximum, 'OUTPUT_INVALID');
  const bytes = readFileSync(path);
  requireValue(bytes.length <= maximum, 'OUTPUT_INVALID'); return bytes;
}
function object(value: unknown): Record<string, unknown> {
  requireValue(value !== null && typeof value === 'object' && !Array.isArray(value), 'OUTPUT_INVALID');
  return value as Record<string, unknown>;
}
function json(bytes: Buffer): unknown { return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)); }
function contained(root: string, path: string): boolean {
  const remainder = relative(root, path);
  return remainder === '' || (remainder !== '..' && !remainder.startsWith('..' + sep) && !isAbsolute(remainder));
}
function captureConfig(input: LocalMemoryEmbeddingConfig): LocalMemoryEmbeddingConfig {
  const c = { ...input };
  for (const path of [c.pythonPath, c.workerPath, c.modelDir, c.manifestPath, c.evidenceRoot])
    requireValue(typeof path === 'string' && isAbsolute(path) && !path.includes('\0'), 'CONFIG_INVALID');
  requireValue(/^[a-f0-9]{64}$/.test(c.manifestSha256) && /^(?:cpu|cuda:(?:0|[1-9][0-9]?))$/.test(c.device), 'CONFIG_INVALID');
  requireValue(c.evidenceMode === undefined || c.evidenceMode === 'runtime'
    || c.evidenceMode === 'evaluation-replay', 'CONFIG_INVALID');
  for (const path of [c.pythonPath, c.workerPath, c.manifestPath]) requireValue(statSync(path).isFile(), 'CONFIG_INVALID');
  requireValue(statSync(c.modelDir).isDirectory() && statSync(c.evidenceRoot).isDirectory(), 'CONFIG_INVALID');
  const root = realpathSync(c.evidenceRoot), model = realpathSync(c.modelDir);
  requireValue(!contained(realpathSync(SOURCE_ROOT), root) && !contained(model, root)
    && !root.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part))
    && (process.platform !== 'win32' || parse(root).root.toUpperCase() === 'D:\\'), 'EVIDENCE_ROOT_INVALID');
  return Object.freeze({ pythonPath: resolve(c.pythonPath), workerPath: resolve(c.workerPath), modelDir: resolve(c.modelDir),
    manifestPath: resolve(c.manifestPath), manifestSha256: c.manifestSha256, device: c.device, evidenceRoot: root, evidenceMode: c.evidenceMode ?? 'runtime' });
}
function inputText(value: string): string {
  requireValue(typeof value === 'string' && value.trim().length > 0 && !value.includes('\0')
    && !/[\ud800-\udfff]/u.test(value) && Buffer.byteLength(value, 'utf8') <= MAX_TEXT_BYTES, 'INPUT_INVALID');
  return value;
}
type Captured = Readonly<{
  requestHash: string; query: string; candidates: readonly Readonly<{ ref: Readonly<SourceRef>; text: string }>[];
  signal: AbortSignal; gate: () => boolean;
}>;
function captureRequest(request: LocalMemoryEmbeddingRequest): Captured {
  try {
    text(request.requestId, 128);
    requireValue(Array.isArray(request.candidates) && request.candidates.length <= 4
      && request.signal instanceof AbortSignal && typeof request.validateBeforeSend === 'function', 'INPUT_INVALID');
    aborted(request.signal); // Check the original native signal before any physical work.
    const query = inputText(request.query);
    const references = request.candidates.length === 0 ? [] : refs(request.candidates.map(candidate => ({
      id: candidate.ref.id, revision: candidate.ref.revision })));
    return { requestHash: hash(request.requestId), query, signal: request.signal, gate: request.validateBeforeSend,
      candidates: request.candidates.map((candidate, i) => ({ ref: Object.freeze(references[i]!), text: inputText(candidate.text) })) };
  } catch { throw error('INPUT_INVALID'); }
}

type ChildClose = { dispatched: boolean; pid: number | null; exitCode: number | null; signal: string | null; failure: string | null };
/** No timeout/kill ACK can settle this promise: only no-spawn or the owned child's close does. */
function launch(c: LocalMemoryEmbeddingConfig, args: readonly string[], environment: NodeJS.ProcessEnv, request: Captured,
  pipe: { input: Buffer; output: Buffer[] } | null): Promise<ChildClose> {
  return new Promise(resolveClose => {
    let child: ChildProcess | undefined, failure: string | null = null, killRequested = false;
    const cleanup = (): void => { Reflect.apply(removeListener, request.signal, ['abort', cancel]); };
    const stop = (): void => {
      if (!child || killRequested) return; killRequested = true;
      try { child.kill('SIGKILL'); } catch { /* Actual close is still required; no automatic retry. */ }
    };
    const cancel = (): void => {
      failure ??= 'ABORTED';
      stop();
    };
    const noSpawn = (code: string): void => {
      cleanup(); resolveClose({ dispatched: false, pid: null, exitCode: null, signal: null, failure: code });
    };
    Reflect.apply(addListener, request.signal, ['abort', cancel, { once: true }]);
    if (aborted(request.signal)) { noSpawn('ABORTED'); return; }
    let permitted: boolean;
    try { permitted = request.gate() === true; } catch { noSpawn('GATE_REFUSED'); return; }
    if (aborted(request.signal)) { noSpawn('ABORTED'); return; }
    if (!permitted) { noSpawn('GATE_REFUSED'); return; }
    // All input/environment/arguments are captured. No await, IO or caller callback between gate and spawn.
    try { child = spawn(c.pythonPath, [...args], { shell: false, windowsHide: true, stdio: [pipe ? 'pipe' : 'ignore', 'pipe', 'pipe'], env: environment }); }
    catch { noSpawn('SPAWN_FAILED'); return; }
    const owned = child;
    owned.once('close', (exitCode, signal) => {
      cleanup(); resolveClose({ dispatched: owned.pid !== undefined, pid: owned.pid ?? null,
        exitCode, signal, failure: aborted(request.signal) ? 'ABORTED' : failure });
    });
    owned.on('error', () => {
      failure ??= 'PROCESS_ERROR';
      stop();
    });
    if (pipe) {
      let outputBytes = 0;
      owned.stdout?.on('data', (chunk: Buffer) => {
        outputBytes += chunk.length;
        if (outputBytes <= 262144 && !failure) pipe.output.push(chunk);
        else if (outputBytes > 262144) { failure ??= 'OUTPUT_INVALID'; stop(); }
      });
      owned.stdin?.once('error', () => { failure ??= 'PROCESS_IO_ERROR'; stop(); });
    }
    // A Windows venv may have a redirector PID. Its Python child inherits these
    // pipes; close must wait for their EOF too. Drain without storing/logging text.
    for (const stream of [owned.stdout, owned.stderr]) {
      if (!stream) continue; // Early spawn errors can return before stdio is initialized.
      stream.once('error', () => {
        failure ??= 'PROCESS_IO_ERROR';
        stop();
      });
      stream.resume();
    }
    if (aborted(request.signal)) cancel();
    else if (pipe) owned.stdin?.end(pipe.input);
  });
}

function vector(value: unknown): readonly number[] {
  requireValue(Array.isArray(value) && value.length === DIMENSION
    && value.every(item => typeof item === 'number' && Number.isFinite(item)), 'OUTPUT_INVALID');
  requireValue(Math.abs(Math.hypot(...value) - 1) <= 1e-5, 'OUTPUT_INVALID');
  return Object.freeze([...value]);
}
function readResult(c: LocalMemoryEmbeddingConfig, output: string, request: Captured, input: Buffer, workerSha256: string, piped: Buffer[] | null): LocalMemoryEmbeddingResult {
  const report = object(json(boundedFile(join(output, 'report.json'), 262144)));
  const index = object(json(boundedFile(join(output, 'INDEX.json'), 16384)));
  const bytes = piped ? Buffer.concat(piped) : boundedFile(join(output, 'embeddings.jsonl'), 262144);
  const rows = 1 + request.candidates.length;
  const model = object(report.model), source = object(report.input), result = object(report.output), policy = object(report.policy);
  requireValue(report.format === 'memory-e5-report-v1' && report.status === 'complete'
    && report.workerSha256 === workerSha256 && index.format === 'memory-e5-run-index-v1' && index.state === 'COMPLETE'
    && model.modelId === MODEL_ID && model.revision === MODEL_REVISION && model.manifestSha256 === c.manifestSha256
    && source.sha256 === hash(input) && source.bytes === input.length && source.rows === rows
    && source.queryRows === 1 && source.passageRows === rows - 1
    && result.path === (piped ? 'stdout' : 'embeddings.jsonl') && result.sha256 === hash(bytes) && result.bytes === bytes.length
    && Array.isArray(result.shape) && result.shape.length === 2 && result.shape[0] === rows && result.shape[1] === DIMENSION
    && result.dtype === 'float32' && object(report.actual).rowsWritten === rows
    && typeof report.durationSeconds === 'number' && Number.isFinite(report.durationSeconds) && report.durationSeconds >= 0
    && policy.device === c.device && policy.batchSize === 5 && policy.maxLength === 512
    && policy.prefix === 'KIND_COLON_SPACE_FOR_ALL_LANGUAGES' && policy.pooling === 'ATTENTION_MASK_MEAN'
    && policy.normalization === 'L2' && policy.training === false && policy.network === 'LOCAL_FILES_ONLY_OFFLINE', 'REPORT_MISMATCH');
  const content = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  const lines = content.endsWith('\n') ? content.slice(0, -1).split('\n') : content.split('\n');
  requireValue(lines.length === rows, 'OUTPUT_INVALID');
  const embeddings = lines.map((line, i) => {
    const row = object(JSON.parse(line));
    requireValue(Object.keys(row).length === 2 && Object.hasOwn(row, 'id') && Object.hasOwn(row, 'embedding')
      && row.id === (i === 0 ? 'query' : `candidate-${i - 1}`), 'OUTPUT_INVALID');
    return vector(row.embedding);
  });
  return Object.freeze({ query: embeddings[0]!, candidates: Object.freeze(request.candidates.map((candidate, i) =>
    Object.freeze({ ref: candidate.ref, embedding: embeddings[i + 1]! }))) });
}

/** Finite local inference only. The original Host owns permission, deadline, native refs and final validation. */
export function createLocalMemoryEmbedding(config: LocalMemoryEmbeddingConfig): Readonly<{
  encode(request: LocalMemoryEmbeddingRequest): Promise<LocalMemoryEmbeddingResult>;
}> {
  let c: LocalMemoryEmbeddingConfig, workerSha256: string;
  try { c = captureConfig(config); workerSha256 = hash(boundedFile(c.workerPath, 1024 * 1024)); }
  catch (cause) { throw cause instanceof CoreError ? cause : error('CONFIG_INVALID'); }
  let busy = false;
  return Object.freeze({ async encode(inputRequest: LocalMemoryEmbeddingRequest): Promise<LocalMemoryEmbeddingResult> {
    requireValue(!busy, 'BUSY'); busy = true;
    let directory: string | null = null, outcome: ChildClose | null = null;
    const started = performance.now();
    const save = (status: string, code: string | null): void => {
      if (directory === null) return;
      writeFileSync(join(directory, 'result.json'), JSON.stringify({ format: 'local-memory-embedding-result-v1', status, code,
        child: outcome, physicalSettled: true, durationSeconds: (performance.now() - started) / 1000 }) + '\n', { flag: 'wx' });
    };
    try {
      const request = captureRequest(inputRequest);
      requireValue(!aborted(request.signal), 'ABORTED');
      const rows = [{ id: 'query', text: request.query, kind: 'query' }, ...request.candidates.map((candidate, i) =>
        ({ id: `candidate-${i}`, text: candidate.text, kind: 'passage' }))];
      const input = Buffer.from(rows.map(row => JSON.stringify(row)).join('\n') + '\n', 'utf8');
      directory = mkdtempSync(join(c.evidenceRoot, 'local-encode-'));
      const replay = c.evidenceMode === 'evaluation-replay';
      const temporary = join(directory, 'temp'), output = join(directory, 'output');
      const inputPath = replay ? join(directory, 'input.jsonl') : '-';
      const pipe = replay ? null : { input, output: [] as Buffer[] };
      writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ format: 'local-memory-embedding-index-v1',
        scope: 'ONE_EXPLICIT_LOCAL_BATCH_NOT_RETRIEVAL_ACCEPTANCE', requestIdSha256: request.requestHash,
        workerSha256, manifestSha256: c.manifestSha256, device: c.device, rows: rows.length,
        ...(replay ? { candidateRefs: request.candidates.map(candidate => candidate.ref) } : {}),
        inputSha256: hash(input), input: replay ? 'input.jsonl' : 'stdin', output: 'output', result: 'result.json' }) + '\n', { flag: 'wx' });
      mkdirSync(temporary);
      if (replay) writeFileSync(inputPath, input, { flag: 'wx' });
      const args = ['-I', '-B', c.workerPath, '--model-dir', c.modelDir, '--manifest', c.manifestPath,
        '--manifest-sha256', c.manifestSha256, '--input', inputPath, '--output-dir', output, '--device', c.device, '--batch-size', '5'];
      const environment = { ...process.env, TEMP: temporary, TMP: temporary, TMPDIR: temporary };
      requireValue(hash(boundedFile(c.workerPath, 1024 * 1024)) === workerSha256, 'WORKER_CHANGED');
      outcome = await launch(c, args, environment, request, pipe);
      if (outcome.failure) throw error(outcome.failure);
      requireValue(outcome.dispatched && outcome.exitCode === 0 && outcome.signal === null, 'WORKER_FAILED');
      requireValue(!aborted(request.signal), 'ABORTED');
      const result = readResult(c, output, request, input, workerSha256, pipe?.output ?? null);
      save('complete', null); return result;
    } catch (cause) {
      const failure = cause instanceof CoreError && cause.code.startsWith('LOCAL_MEMORY_EMBEDDING_') ? cause : error('INVALID_RESULT_OR_IO');
      try { save(outcome?.dispatched ? 'failed-after-close' : 'not-dispatched', failure.code); } catch { /* Keep original artifacts/failure. */ }
      throw failure;
    } finally { busy = false; }
  } });
}
