import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, parse, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const worker = fileURLToPath(new URL('../scripts/memory-embedding-worker.py', import.meta.url));
const sourceRoot = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const python = process.env.MEMORY_EMBEDDING_PYTHON ?? 'python';
const revision = '614241f622f53c4eeff9890bdc4f31cfecc418b3';
const sha = (data: string | Buffer) => createHash('sha256').update(data).digest('hex');
const bridge = String.raw`
import json, pathlib, runpy, sys
worker = runpy.run_path(sys.argv[1], run_name="synthetic_worker_test")
# Node writes UTF-8 bytes; isolated Python must not use the Windows console code page.
request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
try:
    if request["operation"] == "import":
        result = {"heavyImported": any(name in sys.modules for name in ("torch", "transformers", "tokenizers"))}
    elif request["operation"] == "input":
        rows, report = worker["read_rows"](pathlib.Path(request["path"]))
        result = {"report": report, "texts": [worker["prefixed_text"](row) for row in rows]}
    elif request["operation"] == "manifest":
        result = worker["verify_artifacts"](pathlib.Path(request["model"]), pathlib.Path(request["manifest"]), request["pin"])
    elif request["operation"] == "pool":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        result = []
        for variant in request["variants"]:
            hidden = torch.zeros((1, 3, 384), dtype=torch.float32, device="cpu")
            hidden[0, 0, 0], hidden[0, 1, 1] = 6, 8
            hidden[0, 2, :] = float("nan")
            mask = torch.tensor([[1, 1, 0]], device="cpu")
            if variant == "empty": mask.zero_()
            if variant == "zero": hidden.zero_()
            if variant == "nonfinite": hidden[0, 0, 0] = float("nan")
            if variant == "fractional": mask = mask.float(); mask[0, 0] = 0.5
            if variant == "shape": hidden = hidden[:, :, :383]
            try:
                value = worker["pool_and_normalize"](hidden, mask)
                result.append({"vector": value[0].tolist(), "shape": list(value.shape), "device": str(value.device)})
            except worker["WorkerError"] as error:
                result.append({"code": str(error)})
    print(json.dumps({"ok": True, "value": result}, allow_nan=False))
except worker["WorkerError"] as error:
    print(json.dumps({"ok": False, "code": str(error)}))
`;

function fixture(t: TestContext) {
  const parent = realpathSync(tmpdir()), location = relative(sourceRoot, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location), 'TEMP_MUST_BE_EXTERNAL');
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  if (process.platform === 'win32') assert.equal(parse(parent).root.toUpperCase(), 'D:\\');
  const directory = mkdtempSync(join(parent, 'memory-embedding-worker-'));
  t.diagnostic('SYNTHETIC_WORKER_TEMP_RETAINED: ' + directory);
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'DEVELOPER_WORKER_TEST_NO_MODEL' }));
  const temp = join(directory, 'temp'), model = join(directory, 'model'); mkdirSync(temp); mkdirSync(model);
  const contents: Record<string, string> = {
    'config.json': JSON.stringify({ model_type: 'bert', architectures: ['BertModel'], hidden_size: 384,
      num_hidden_layers: 12, max_position_embeddings: 512 }),
    'tokenizer_config.json': JSON.stringify({ tokenizer_class: 'XLMRobertaTokenizer', model_max_length: 512 }),
    'tokenizer.json': '{}', 'special_tokens_map.json': '{}', 'model.safetensors': 'SYNTHETIC_NOT_A_MODEL',
  };
  for (const [name, data] of Object.entries(contents)) writeFileSync(join(model, name), data);
  const manifest = join(directory, 'manifest.json'), input = join(directory, 'input.jsonl');
  const description = { format: 'memory-e5-artifacts-v1', modelId: 'intfloat/multilingual-e5-small', revision,
    files: Object.entries(contents).map(([path, data]) => ({ path, bytes: Buffer.byteLength(data), sha256: sha(data) })) };
  const saveManifest = () => { const data = JSON.stringify(description); writeFileSync(manifest, data); return sha(data); };
  const pin = saveManifest();
  writeFileSync(input, JSON.stringify({ id: 'synthetic-1', text: 'SYNTHETIC_ONLY', kind: 'query' }) + '\n');
  const environment = { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp, CUDA_VISIBLE_DEVICES: '' };
  const call = (request: Record<string, unknown>) => {
    const result = spawnSync(python, ['-I', '-B', '-c', bridge, worker], { input: JSON.stringify(request),
      encoding: 'utf8', env: environment, timeout: 30_000, windowsHide: true, maxBuffer: 1024 * 1024 });
    assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
    return JSON.parse(result.stdout) as { ok: boolean; code?: string; value?: any };
  };
  const cli = (extra: string[] = [], output = join(directory, 'run')) => {
    const result = spawnSync(python, ['-I', '-B', worker, '--model-dir', model, '--manifest', manifest,
      '--manifest-sha256', pin, '--input', input, '--output-dir', output, '--device', 'cpu', ...extra],
    { encoding: 'utf8', env: environment, timeout: 30_000, windowsHide: true, maxBuffer: 1024 * 1024 });
    assert.equal(result.error, undefined); assert.equal(result.stderr, '');
    return { ...result, output, response: JSON.parse(result.stdout) as { status: string; code: string } };
  };
  return { directory, model, manifest, input, description, pin, saveManifest, call, cli };
}

test('worker import is stdlib-only and prefixes Chinese/Japanese inputs without changing their text', t => {
  const f = fixture(t);
  assert.deepEqual(f.call({ operation: 'import' }), { ok: true, value: { heavyImported: false } });
  const data = [JSON.stringify({ id: 'zh', text: '合成记忆查询', kind: 'query' }),
    JSON.stringify({ id: 'ja', text: '合成された記録', kind: 'passage' })].join('\r\n') + '\r\n';
  writeFileSync(f.input, data);
  const result = f.call({ operation: 'input', path: f.input }); assert.equal(result.ok, true);
  assert.deepEqual(result.value.texts, ['query: 合成记忆查询', 'passage: 合成された記録']);
  assert.deepEqual(result.value.report, { sha256: sha(data), bytes: Buffer.byteLength(data), rows: 2, queryRows: 1, passageRows: 1 });
});

test('bounded input rejects malformed rows without accepting duplicate keys or identifiers', t => {
  const f = fixture(t), valid = JSON.stringify({ id: 'a', text: 'SYNTHETIC_ONLY', kind: 'query' });
  const cases: Array<[string | Buffer, string]> = [
    ['', 'INPUT_ROW_LIMIT'], ['\n', 'INPUT_LINE_INVALID'], [valid + '\n' + valid, 'INPUT_ID_INVALID'],
    ['{"id":"a","id":"b","text":"x","kind":"query"}', 'JSON_INVALID'],
    ['{"id":"a","text":NaN,"kind":"query"}', 'JSON_INVALID'],
    [Buffer.from([0xff]), 'JSON_INVALID'],
    [JSON.stringify({ id: 'a', text: '\ud800', kind: 'query' }), 'INPUT_TEXT_INVALID'],
    [JSON.stringify({ id: 'a', text: '中'.repeat(10923), kind: 'query' }), 'INPUT_TEXT_INVALID'],
    [JSON.stringify({ id: 'a', text: 'x', kind: 'document' }), 'INPUT_KIND_INVALID'],
    [JSON.stringify({ id: 'a', text: 'x', kind: 'query', extra: true }), 'INPUT_FIELDS_INVALID'],
    [Array.from({ length: 4097 }, (_, i) => JSON.stringify({ id: String(i), text: 'x', kind: 'query' })).join('\n'), 'INPUT_ROW_LIMIT'],
    [Buffer.alloc(16 * 1024 * 1024 + 1, 32), 'FILE_TOO_LARGE'],
  ];
  for (const [data, code] of cases) {
    writeFileSync(f.input, data);
    assert.deepEqual(f.call({ operation: 'input', path: f.input }), { ok: false, code });
  }
});

test('local manifest binds the fixed revision and all five actual file digests', t => {
  const f = fixture(t), request = { operation: 'manifest', model: f.model, manifest: f.manifest, pin: f.pin };
  const accepted = f.call(request); assert.equal(accepted.ok, true);
  assert.equal(accepted.value.revision, revision); assert.equal(accepted.value.manifestSha256, f.pin);
  assert.deepEqual(accepted.value.files, [...f.description.files].sort((a, b) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  assert.deepEqual(f.call({ ...request, pin: '0'.repeat(64) }), { ok: false, code: 'MANIFEST_HASH_MISMATCH' });
  writeFileSync(join(f.model, 'model.safetensors'), 'SYNTHETIC_CHANGED_BYTES');
  assert.deepEqual(f.call(request), { ok: false, code: 'ARTIFACT_HASH_MISMATCH' });
});

test('manifest refuses alternate revision, path traversal, duplicate files, and unlisted loader artifacts', t => {
  const f = fixture(t), request = { operation: 'manifest', model: f.model, manifest: f.manifest, pin: f.pin };
  f.description.revision = 'a'.repeat(40);
  assert.deepEqual(f.call({ ...request, pin: f.saveManifest() }), { ok: false, code: 'MANIFEST_REVISION_INVALID' });
  f.description.revision = revision;
  const first = f.description.files[0]!.path;
  f.description.files[0]!.path = '../config.json';
  assert.deepEqual(f.call({ ...request, pin: f.saveManifest() }), { ok: false, code: 'MANIFEST_FILES_INVALID' });
  f.description.files[0]!.path = f.description.files[1]!.path;
  assert.deepEqual(f.call({ ...request, pin: f.saveManifest() }), { ok: false, code: 'MANIFEST_FILES_INVALID' });
  f.description.files[0]!.path = first;
  const pin = f.saveManifest(); writeFileSync(join(f.model, 'pytorch_model.bin'), 'NOT_ALLOWED');
  assert.deepEqual(f.call({ ...request, pin }), { ok: false, code: 'MODEL_DIRECTORY_NOT_EXACT' });
});

test('actual CPU tensor pooling excludes padding and normalizes a hand-calculated non-axis vector', t => {
  const f = fixture(t), result = f.call({ operation: 'pool', variants: ['normal', 'empty', 'fractional', 'zero', 'nonfinite', 'shape'] });
  assert.equal(result.ok, true);
  assert.deepEqual(result.value[0].shape, [1, 384]); assert.equal(result.value[0].device, 'cpu');
  const vector = result.value[0].vector as number[];
  assert(Math.abs(vector[0]! - 0.6) < 1e-6); assert(Math.abs(vector[1]! - 0.8) < 1e-6);
  assert(vector.slice(2).every(value => value === 0));
  assert.deepEqual(result.value.slice(1), ['ATTENTION_MASK_INVALID', 'ATTENTION_MASK_INVALID',
    'EMBEDDING_NUMERIC_INVALID', 'EMBEDDING_NUMERIC_INVALID', 'MODEL_SHAPE_INVALID'].map(code => ({ code })));
});

test('CLI refuses invalid input before model loading, preserves failed INDEX, and never reuses output', t => {
  const f = fixture(t); writeFileSync(f.input, '{"SYNTHETIC_PRIVATE_TEXT":"must-not-appear"}\n');
  const result = f.cli(); assert.equal(result.status, 1);
  assert.deepEqual(result.response, { status: 'failed', code: 'INPUT_FIELDS_INVALID' });
  const index = JSON.parse(readFileSync(join(result.output, 'INDEX.json'), 'utf8'));
  assert.equal(index.state, 'FAILED'); assert.equal(index.code, 'INPUT_FIELDS_INVALID');
  const report = readFileSync(join(result.output, 'report.json'), 'utf8');
  assert(!report.includes('SYNTHETIC_PRIVATE_TEXT')); assert(!report.includes('must-not-appear'));
  assert.deepEqual(f.cli().response, { status: 'failed', code: 'OUTPUT_EXISTS' });
  assert.deepEqual(f.cli(['--device', 'automatic']).response, { status: 'failed', code: 'DEVICE_INVALID' });
  assert.deepEqual(f.cli(['--batch-size', '17']).response, { status: 'failed', code: 'BATCH_SIZE_INVALID' });
});
