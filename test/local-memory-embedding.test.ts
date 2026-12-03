import test from 'node:test';
import type { TestContext } from 'node:test';
import assert from 'node:assert/strict';
import childProcess, { spawnSync } from 'node:child_process';
import { EventEmitter, getEventListeners } from 'node:events';
import { syncBuiltinESMExports } from 'node:module';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, parse, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createLocalMemoryEmbedding } from '../src/local-memory-embedding.ts';
import type { LocalMemoryEmbeddingConfig, LocalMemoryEmbeddingRequest } from '../src/local-memory-embedding.ts';

const sourceRoot = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const sha = (data: string | Buffer): string => createHash('sha256').update(data).digest('hex');
// Explicit synthetic process, not the real E5 worker/model or evidence of embedding quality.
const fakeWorker = String.raw`
import argparse, hashlib, json, os, pathlib, sys, time
p = argparse.ArgumentParser()
for key in ('model-dir', 'manifest', 'manifest-sha256', 'input', 'output-dir', 'device', 'batch-size'):
    p.add_argument('--' + key, required=True)
a = p.parse_args()
output = pathlib.Path(a.output_dir)
output.mkdir()
run = output.parent
mode = json.loads((pathlib.Path(a.model_dir) / 'synthetic.json').read_text(encoding='utf-8'))['mode']
assert a.device == 'cpu' and a.batch_size == '5'
assert os.environ['TEMP'] == os.environ['TMP'] == os.environ['TMPDIR'] == str(run / 'temp')
live = a.input == '-'
source = sys.stdin.buffer.read() if live else pathlib.Path(a.input).read_bytes()
rows = [json.loads(line) for line in source.decode('utf-8').splitlines()]
assert rows[0]['kind'] == 'query' and all(row['kind'] == 'passage' for row in rows[1:])
assert 1 <= len(rows) <= 5
(run / 'started.pending.json').write_text(json.dumps({'pid': os.getpid(), 'parentPid': os.getppid(),
    'pythonVersion': sys.version, 'heavyImported': any(
    name in sys.modules for name in ('torch', 'transformers', 'tokenizers'))}), encoding='utf-8')
os.replace(run / 'started.pending.json', run / 'started.json')
if mode == 'block':
    while True:
        time.sleep(0.02)
if mode == 'exit':
    sys.exit(7)
vectors = []
for i, row in enumerate(rows):
    v = [0.0] * 384
    v[i] = 1.0
    vectors.append({'id': row['id'], 'embedding': v})
if mode == 'reordered': vectors.reverse()
if mode == 'duplicate': vectors[-1]['id'] = 'query'
if mode == 'dimension': vectors[0]['embedding'].pop()
if mode == 'norm': vectors[0]['embedding'][0] = 0.5
if mode == 'nonfinite': vectors[0]['embedding'][0] = float('nan')
if mode == 'extra': vectors.append({'id': 'extra', 'embedding': vectors[0]['embedding']})
encoded = (''.join(json.dumps(row) + '\n' for row in vectors)).encode('utf-8')
if live:
    sys.stdout.buffer.write((b'x' * 262145) if mode == 'oversized' else encoded)
else:
    (output / 'embeddings.jsonl').write_bytes(encoded)
report = {'format': 'memory-e5-report-v1', 'status': 'complete',
    'workerSha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
    'model': {'modelId': 'intfloat/multilingual-e5-small', 'revision': '614241f622f53c4eeff9890bdc4f31cfecc418b3',
              'manifestSha256': a.manifest_sha256},
    'input': {'sha256': hashlib.sha256(source).hexdigest(), 'bytes': len(source), 'rows': len(rows),
              'queryRows': 1, 'passageRows': len(rows) - 1},
    'output': {'sha256': hashlib.sha256(encoded).hexdigest(), 'bytes': len(encoded), 'path': 'stdout' if live else 'embeddings.jsonl',
               'shape': [len(rows), 384], 'dtype': 'float32'},
    'policy': {'device': a.device, 'batchSize': 5, 'maxLength': 512,
               'prefix': 'KIND_COLON_SPACE_FOR_ALL_LANGUAGES', 'pooling': 'ATTENTION_MASK_MEAN',
               'normalization': 'L2', 'training': False, 'network': 'LOCAL_FILES_ONLY_OFFLINE'},
    'actual': {'rowsWritten': len(rows)}, 'durationSeconds': 0.0}
if mode == 'wrong-input': report['input']['sha256'] = '0' * 64
if mode == 'wrong-model': report['model']['manifestSha256'] = '0' * 64
if mode == 'wrong-source': report['workerSha256'] = '0' * 64
if mode == 'wrong-output': report['output']['sha256'] = '0' * 64
if mode == 'wrong-device': report['policy']['device'] = 'cuda:0'
(output / 'report.json').write_text(json.dumps(report), encoding='utf-8')
(output / 'INDEX.json').write_text(json.dumps({'format': 'memory-e5-run-index-v1',
    'state': 'RUNNING' if mode == 'incomplete' else 'COMPLETE'}), encoding='utf-8')
`;
let python: string | undefined;
function fixture(t: TestContext, mode = 'success') {
  const parent = realpathSync(tmpdir()), location = relative(sourceRoot, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location), 'TEMP_MUST_BE_EXTERNAL');
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  if (process.platform === 'win32') assert.equal(parse(parent).root.toUpperCase(), 'D:\\');
  const directory = mkdtempSync(join(parent, 'local-embedding-test-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_PROCESS_ONLY_NO_E5_MODEL' }) + '\n');
  t.diagnostic('SYNTHETIC_EVIDENCE_RETAINED: ' + directory);
  const environment = { ...process.env, TEMP: directory, TMP: directory, TMPDIR: directory, CUDA_VISIBLE_DEVICES: '' };
  if (python === undefined) {
    const discovery = spawnSync(process.env.MEMORY_EMBEDDING_PYTHON ?? 'python', ['-I', '-B', '-c', 'import sys; sys.stdout.buffer.write(sys.executable.encode("utf-8"))'],
      { encoding: 'utf8', env: environment, windowsHide: true, timeout: 10_000 });
    assert.equal(discovery.error, undefined); assert.equal(discovery.status, 0);
    python = discovery.stdout.trim(); assert(isAbsolute(python));
  }
  const modelDir = join(directory, 'model'), evidenceRoot = join(directory, 'evidence');
  mkdirSync(modelDir); mkdirSync(evidenceRoot);
  writeFileSync(join(modelDir, 'synthetic.json'), JSON.stringify({ mode }));
  const workerPath = join(directory, 'synthetic-worker.py'), manifestPath = join(directory, 'manifest.json');
  writeFileSync(workerPath, fakeWorker); writeFileSync(manifestPath, 'SYNTHETIC_NOT_A_MODEL_MANIFEST');
  const config: LocalMemoryEmbeddingConfig = { pythonPath: python, workerPath, modelDir, manifestPath,
    manifestSha256: sha(readFileSync(manifestPath)), device: 'cpu', evidenceRoot, evidenceMode: 'evaluation-replay' };
  const runs = (): string[] => readdirSync(evidenceRoot).map(name => join(evidenceRoot, name));
  return { directory, config, runs, setMode(value: string) { writeFileSync(join(modelDir, 'synthetic.json'), JSON.stringify({ mode: value })); } };
}
const request = (override: Partial<LocalMemoryEmbeddingRequest> = {}): LocalMemoryEmbeddingRequest => ({
  requestId: 'synthetic-local-request', query: '合成查询 日本語 🚀',
  candidates: [{ ref: { id: 'synthetic-source', revision: 3 }, text: '合成 passage 日本語。' }],
  signal: new AbortController().signal, validateBeforeSend: () => true, ...override,
});
const readJson = (path: string): any => JSON.parse(readFileSync(path, 'utf8'));
const unavailable = (cause: unknown): boolean => cause instanceof Error && /^LOCAL_MEMORY_EMBEDDING_/u.test(cause.message);
async function waitForFile(path: string): Promise<void> {
  const limit = Date.now() + 10_000;
  while (!existsSync(path)) {
    if (Date.now() >= limit) throw new Error('SYNTHETIC_CHILD_START_TIMEOUT');
    await new Promise(resolve => setTimeout(resolve, 10));
  }
}

test('finite synthetic process preserves UTF-8, exact refs, roles and unit vectors through the real CLI shape', async t => {
  const f = fixture(t), adapter = createLocalMemoryEmbedding(f.config);
  const candidates = Array.from({ length: 4 }, (_, i) => ({ ref: { id: `synthetic-${i}`, revision: i + 1 }, text: `合成 passage ${i} 日本語` }));
  let gates = 0;
  const result = await adapter.encode(request({ candidates, validateBeforeSend() {
    gates++; const run = f.runs()[0]!;
    assert(existsSync(join(run, 'INDEX.json')) && existsSync(join(run, 'temp')) && existsSync(join(run, 'input.jsonl')));
    assert(!existsSync(join(run, 'output')) && !existsSync(join(run, 'started.json')));
    return true;
  } }));
  assert.equal(gates, 1); assert.equal(f.runs().length, 1);
  assert.equal(result.query.length, 384); assert.equal(result.query[0], 1);
  assert.deepEqual(result.candidates.map(item => item.ref), candidates.map(item => item.ref));
  result.candidates.forEach((item, i) => { assert.equal(item.embedding.length, 384); assert.equal(item.embedding[i + 1], 1); });
  const run = f.runs()[0]!, input = readFileSync(join(run, 'input.jsonl'), 'utf8').trimEnd().split('\n').map(line => JSON.parse(line));
  assert.equal(input.length, 5); assert.equal(input[0].text, '合成查询 日本語 🚀');
  assert.deepEqual(input.map(row => row.kind), ['query', 'passage', 'passage', 'passage', 'passage']);
  const closed = readJson(join(run, 'result.json'));
  assert.equal(closed.status, 'complete'); assert.equal(closed.physicalSettled, true);
  assert.equal(closed.child.dispatched, true); assert.equal(closed.child.exitCode, 0);
  assert.equal(readJson(join(run, 'started.json')).heavyImported, false);
  assert(Object.isFrozen(result) && Object.isFrozen(result.query) && Object.isFrozen(result.candidates[0]!.ref));
});

test('zero candidates still encodes one query and factory/request data are detached before the gate', async t => {
  const f = fixture(t), config = { ...f.config }, adapter = createLocalMemoryEmbedding(config);
  config.workerPath = join(f.directory, 'not-the-captured-worker.py');
  const candidate = { ref: { id: 'original-ref', revision: 1 }, text: 'Original synthetic passage.' };
  const call = { requestId: 'copy-input', query: 'Original query.', candidates: [candidate],
    signal: new AbortController().signal, validateBeforeSend: () => true };
  call.validateBeforeSend = () => {
    call.query = 'Changed at gate'; candidate.ref.id = 'wrong-ref'; candidate.ref.revision = 9; candidate.text = 'Changed at gate'; return true;
  };
  const result = await adapter.encode(call);
  assert.deepEqual(result.candidates[0]!.ref, { id: 'original-ref', revision: 1 });
  const input = readFileSync(join(f.runs()[0]!, 'input.jsonl'), 'utf8');
  assert(input.includes('Original query.') && input.includes('Original synthetic passage.')); assert(!input.includes('Changed at gate'));
  const single = await adapter.encode(request({ candidates: [] }));
  assert.equal(single.query.length, 384); assert.deepEqual(single.candidates, []); assert.equal(f.runs().length, 2);
});

test('pre-abort, refused/throwing gate, and abort inside gate cannot spawn or call the gate twice', async t => {
  const f = fixture(t), adapter = createLocalMemoryEmbedding(f.config), pre = new AbortController(); pre.abort();
  let gates = 0;
  await assert.rejects(adapter.encode(request({ signal: pre.signal, validateBeforeSend: () => { gates++; return true; } })),
    { message: 'LOCAL_MEMORY_EMBEDDING_ABORTED' });
  assert.equal(gates, 0); assert.equal(f.runs().length, 0);
  for (const kind of ['false', 'throw', 'abort'] as const) {
    const controller = new AbortController();
    const pending = adapter.encode(request({ signal: controller.signal, validateBeforeSend() {
      gates++;
      if (kind === 'throw') throw new Error('SYNTHETIC_GATE_REFUSAL');
      if (kind === 'abort') controller.abort();
      return kind === 'abort';
    } }));
    assert(pending instanceof Promise);
    await assert.rejects(pending, { message: `LOCAL_MEMORY_EMBEDDING_${kind === 'abort' ? 'ABORTED' : 'GATE_REFUSED'}` });
  }
  assert.equal(gates, 3); assert.equal(f.runs().length, 3);
  for (const run of f.runs()) {
    assert(!existsSync(join(run, 'started.json')) && !existsSync(join(run, 'output')));
    assert.equal(readJson(join(run, 'result.json')).child.dispatched, false);
    assert(existsSync(join(run, 'input.jsonl')), 'failed preparations remain retained');
  }
});

test('abort waits for the actual owned process close and concurrent encode is rejected without another process', async t => {
  const f = fixture(t, 'block'), adapter = createLocalMemoryEmbedding(f.config), controller = new AbortController();
  t.after(() => controller.abort());
  const pending = adapter.encode(request({ signal: controller.signal }));
  let settled = false;
  void pending.then(() => { settled = true; }, () => { settled = true; });
  const run = f.runs()[0]!;
  await waitForFile(join(run, 'started.json'));
  const childStarted = readJson(join(run, 'started.json')), pid = childStarted.pid as number;
  assert.equal(process.kill(pid, 0), true, 'the synthetic child really exists before cancellation');
  await assert.rejects(adapter.encode(request()), { message: 'LOCAL_MEMORY_EMBEDDING_BUSY' });
  assert.equal(f.runs().length, 1);
  controller.abort(); await Promise.resolve();
  assert.equal(settled, false, 'requesting kill is not child-close settlement');
  assert(!existsSync(join(run, 'result.json')));
  await assert.rejects(pending, { message: 'LOCAL_MEMORY_EMBEDDING_ABORTED' });
  assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
  const closed = readJson(join(run, 'result.json'));
  assert.equal(closed.status, 'failed-after-close'); assert.equal(closed.physicalSettled, true);
  // Windows venv's redirector and the real Python worker can have different PIDs.
  assert(Number.isSafeInteger(closed.child.pid));
  if (pid !== closed.child.pid) assert.equal(childStarted.parentPid, closed.child.pid, 'actual redirector-to-Python parent chain');
  assert.throws(() => process.kill(closed.child.pid, 0), { code: 'ESRCH' });
  t.diagnostic(`SYNTHETIC_PROCESS_BOUNDARY: launcher=${closed.child.pid}, worker=${pid}, parent=${childStarted.parentPid}; both exited; ${childStarted.pythonVersion}`);
  assert(closed.child.exitCode !== 0 || closed.child.signal !== null);
  f.setMode('success'); assert.equal((await adapter.encode(request())).query[0], 1);
});

test('worker failure remains a single retained failed process and never produces fallback embeddings', async t => {
  const f = fixture(t, 'exit'), adapter = createLocalMemoryEmbedding(f.config);
  let gates = 0;
  await assert.rejects(adapter.encode(request({ validateBeforeSend: () => { gates++; return true; } })),
    { message: 'LOCAL_MEMORY_EMBEDDING_WORKER_FAILED' });
  assert.equal(gates, 1); assert.equal(f.runs().length, 1);
  const closed = readJson(join(f.runs()[0]!, 'result.json'));
  assert.equal(closed.child.exitCode, 7); assert.equal(closed.status, 'failed-after-close');
  assert(existsSync(join(f.runs()[0]!, 'input.jsonl')));
});

test('runtime receipts contain no source literal or embedding file before admission, in flight, after close or rejection', async t => {
  const f = fixture(t);
  const { evidenceMode: _replay, ...defaults } = f.config;
  const encoder = createLocalMemoryEmbedding(defaults);
  const original = request(), markers = [original.query, original.candidates[0]!.text, original.candidates[0]!.ref.id];
  function checkTree(directory: string): void {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) { checkTree(path); continue; }
      assert(!['input.jsonl', 'embeddings.jsonl', 'embeddings.partial.jsonl'].includes(entry.name));
      const bytes = readFileSync(path);
      for (const marker of markers) assert(!bytes.includes(Buffer.from(marker)), entry.name);
    }
  }
  await assert.rejects(encoder.encode(request({ validateBeforeSend: () => { checkTree(defaults.evidenceRoot); return false; } })),
    { message: 'LOCAL_MEMORY_EMBEDDING_GATE_REFUSED' });
  const result = await encoder.encode(original);
  assert.equal(result.query[0], 1); assert.equal(result.candidates[0]!.embedding[1], 1);
  checkTree(defaults.evidenceRoot);
  for (const mode of ['wrong-output', 'oversized', 'exit']) {
    f.setMode(mode); await assert.rejects(encoder.encode(original), unavailable);
    checkTree(defaults.evidenceRoot);
  }
  const prior = new Set(f.runs()), controller = new AbortController();
  f.setMode('block');
  const pending = encoder.encode(request({ signal: controller.signal }));
  const active = f.runs().find(path => !prior.has(path))!;
  await waitForFile(join(active, 'started.json'));
  try { checkTree(defaults.evidenceRoot); } finally { controller.abort(); }
  await assert.rejects(pending, { message: 'LOCAL_MEMORY_EMBEDDING_ABORTED' });
  checkTree(defaults.evidenceRoot);
});

test('IDs, row counts, dimensions, finite unit norm and completed provenance are validated after close', async t => {
  const f = fixture(t), adapter = createLocalMemoryEmbedding(f.config);
  const cases = ['reordered', 'duplicate', 'dimension', 'norm', 'nonfinite', 'extra', 'wrong-input', 'wrong-model',
    'wrong-source', 'wrong-output', 'wrong-device', 'incomplete'];
  let gates = 0;
  for (const mode of cases) {
    f.setMode(mode);
    await assert.rejects(adapter.encode(request({ validateBeforeSend: () => { gates++; return true; } })), unavailable, mode);
  }
  assert.equal(gates, cases.length); assert.equal(f.runs().length, cases.length);
  for (const run of f.runs()) {
    const result = readJson(join(run, 'result.json'));
    assert.equal(result.child.exitCode, 0); assert.equal(result.physicalSettled, true); assert.equal(result.status, 'failed-after-close');
  }
});

test('bounded inputs and changed pinned worker reject before dispatch while preserving native Promise shape', async t => {
  const f = fixture(t), adapter = createLocalMemoryEmbedding(f.config);
  let gates = 0;
  const base = request({ validateBeforeSend: () => { gates++; return true; } });
  for (const input of [request({ ...base, query: '' }), request({ ...base, query: 'x'.repeat(32769) }),
    request({ ...base, query: '\ud800' }), request({ ...base, query: 'a\0b' }),
    request({ ...base, candidates: Array.from({ length: 5 }, (_, i) => ({ ref: { id: `ref-${i}`, revision: 1 }, text: 'synthetic' })) }),
    request({ ...base, candidates: [{ ref: { id: 'same', revision: 1 }, text: 'synthetic' }, { ref: { id: 'same', revision: 2 }, text: 'synthetic' }] })]) {
    const pending = adapter.encode(input); assert(pending instanceof Promise);
    await assert.rejects(pending, { message: 'LOCAL_MEMORY_EMBEDDING_INPUT_INVALID' });
  }
  assert.equal(gates, 0); assert.equal(f.runs().length, 0);
  writeFileSync(f.config.workerPath, fakeWorker + '\n# Explicit synthetic source change.\n');
  await assert.rejects(adapter.encode(base), { message: 'LOCAL_MEMORY_EMBEDDING_WORKER_CHANGED' });
  assert.equal(gates, 0); assert.equal(f.runs().length, 1);
  assert(!existsSync(join(f.runs()[0]!, 'started.json')));
});

test('construction requires explicit supported device and an external evidence root', t => {
  const f = fixture(t);
  for (const device of ['cuda', 'cuda:00', 'cuda:100', 'auto'])
    assert.throws(() => createLocalMemoryEmbedding({ ...f.config, device: device as LocalMemoryEmbeddingConfig['device'] }), unavailable);
  assert.throws(() => createLocalMemoryEmbedding({ ...f.config, pythonPath: 'python' }), unavailable);
  assert.throws(() => createLocalMemoryEmbedding({ ...f.config, evidenceRoot: sourceRoot }), unavailable);
  assert.throws(() => createLocalMemoryEmbedding({ ...f.config, evidenceRoot: f.config.modelDir }), unavailable);
  assert.equal(f.runs().length, 0);
});

test('synthetic EMFILE spawn failure waits for close with absent stdio and removes abort listener', async t => {
  const f = fixture(t), adapter = createLocalMemoryEmbedding(f.config), controller = new AbortController();
  const listenersBefore = getEventListeners(controller.signal, 'abort').length;
  let spawns = 0, gates = 0, kills = 0, settled = false;
  // Reproduce Node's early spawn-error shape; no OS handles are exhausted and no worker is launched.
  const child = Object.assign(new EventEmitter(), { pid: undefined, stdout: undefined, stderr: undefined,
    kill() { kills++; return false; } });
  const spawnMock = t.mock.method(childProcess, 'spawn', (() => { spawns++; return child; }) as unknown as typeof childProcess.spawn);
  syncBuiltinESMExports();
  try {
    const pending = adapter.encode(request({ signal: controller.signal, validateBeforeSend: () => { gates++; return true; } }));
    const completed = pending.then(() => { settled = true; return null; }, cause => { settled = true; return cause as Error; });
    child.emit('error', Object.assign(new Error('SYNTHETIC_EMFILE'), { code: 'EMFILE' }));
    await Promise.resolve(); await Promise.resolve();
    const premature = settled, run = f.runs()[0]!, prematureReport = existsSync(join(run, 'result.json'));
    const closeListeners = child.listenerCount('close');
    child.emit('close', -24, null);
    const cause = await completed;
    t.diagnostic(JSON.stringify({ scope: 'SYNTHETIC_SPAWN_FAILURE', premature, prematureReport, closeListeners,
      error: cause?.message, abortListenersAfterClose: getEventListeners(controller.signal, 'abort').length }));
    assert.equal(premature, false, 'an asynchronous spawn error still requires the owned close notification');
    assert.equal(prematureReport, false, 'no physical settlement is published before close');
    assert.equal(closeListeners, 1); assert.equal(cause?.message, 'LOCAL_MEMORY_EMBEDDING_PROCESS_ERROR');
    assert.equal(getEventListeners(controller.signal, 'abort').length, listenersBefore);
    assert.equal(spawns, 1); assert.equal(gates, 1); assert.equal(kills, 1);
    const result = readJson(join(run, 'result.json'));
    assert.equal(result.child.dispatched, false); assert.equal(result.child.exitCode, -24);
    assert.equal(result.physicalSettled, true); assert(!existsSync(join(run, 'started.json')));
  } finally {
    spawnMock.mock.restore(); syncBuiltinESMExports(); controller.abort();
  }
});
