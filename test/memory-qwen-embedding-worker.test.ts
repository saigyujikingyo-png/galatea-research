import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const worker = fileURLToPath(new URL('../scripts/memory-qwen-embedding-worker.py', import.meta.url));
const python = process.env.MEMORY_EMBEDDING_PYTHON ?? 'python';
const prelude = String.raw`
import contextlib, hashlib, importlib.util, io, json, os, sys, time, types
from pathlib import Path
spec = importlib.util.spec_from_file_location('qwen_worker', sys.argv[1])
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
root = Path(sys.argv[2])
def expect(code, operation):
    try: operation()
    except w.WorkerError as error: assert str(error) == code, str(error)
    else: raise AssertionError('expected ' + code)
def rows(count=2333):
    return [{'rowid': ('q' if i >= 2033 else 'p') + str(i), 'kind': 'query' if i >= 2033 else 'passage',
             'text': '猫 is blue'} for i in range(count)]
def pairs_file(values, name='input.jsonl'):
    path = root / name
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in values), encoding='utf-8')
    return path

def cpu():
    import torch
    torch.set_num_threads(1)
    torch.cuda.is_available = lambda: (_ for _ in ()).throw(AssertionError('CUDA probe in CPU test'))
    return torch

class SyntheticTokenizer:
    is_fast, padding_side, truncation_side = True, 'left', 'right'
    def __init__(self): self.calls = []
    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        # Only the overlong marker uses character lengths; other rows stay tiny.
        lengths = [513 if 'OVERLONG' in text else 4 for text in texts]
        if not kwargs['truncation']: return {'input_ids': [[2] * n for n in lengths]}
        import torch
        used = [min(n, kwargs['max_length']) for n in lengths]
        width = max(used)
        masks = [[0] * (width - n) + [1] * n for n in used]
        # EOS and pad deliberately share id zero; pooling must use the mask.
        ids = [[0] * (width - n) + [2] * (n - 1) + [0] for n in used]
        return {'input_ids': torch.tensor(ids, dtype=torch.long), 'attention_mask': torch.tensor(masks, dtype=torch.long)}

def synthetic_forward(encoded):
    import torch
    mask = encoded['attention_mask']
    hidden = torch.full((*mask.shape, 1024), float('nan'), dtype=torch.float16)
    for i in range(len(mask)):
        index = max(j for j, bit in enumerate(mask[i]) if bit)
        hidden[i, index] = 0
        hidden[i, index, :2] = torch.tensor([3, 4], dtype=torch.float16)
        hidden[i, index, 384:] = 100
    return hidden, mask
`;
function mechanism(name: string, body: string): any {
  const directory = mkdtempSync(join(tmpdir(), 'qwen384-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ name, scope: 'SYNTHETIC_CPU_ONLY_NO_MODEL_OR_GPU' }), { flag: 'wx' });
  const result = spawnSync(python, ['-I', '-B', '-c', prelude + '\n' + body, worker, directory], {
    encoding: 'utf8', cwd: directory, timeout: 60000,
    env: { ...process.env, TEMP: directory, TMP: directory, TMPDIR: directory, CUDA_VISIBLE_DEVICES: '',
      HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', PYTHONDONTWRITEBYTECODE: '1' },
  });
  writeFileSync(join(directory, 'result.json'), JSON.stringify({ status: result.status, signal: result.signal,
    stdout: result.stdout, stderr: result.stderr, error: result.error?.message ?? null }, null, 2), { flag: 'wx' });
  assert.equal(result.status, 0, result.stderr + (result.error?.message ?? ''));
  return JSON.parse(result.stdout);
}

test('strict rowid/Unicode input and fixed full experiment admission stay separate from small pure fixtures', () => {
  const r = mechanism('input-admission', String.raw`
values = rows()
values[0]['text'] = '猫🐈不是蓝色。\n二行'
path = pairs_file(values)
parsed, report = w.read_rows(path)
w.require_experiment_counts(report)
assert parsed == values and report['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
expect('EXPERIMENT_INPUT_COUNT_MISMATCH', lambda: w.require_experiment_counts(w.read_rows(pairs_file(rows(2), 'small.jsonl'))[1]))
for mutation in ('gold', 'duplicate', 'id'):
    bad = rows(2)
    if mutation == 'gold': bad[0]['gold'] = 'hidden'
    elif mutation == 'duplicate': bad[1]['rowid'] = bad[0]['rowid']
    else: bad[0]['id'] = bad[0].pop('rowid')
    expect('INPUT_ID_INVALID' if mutation == 'duplicate' else 'INPUT_FIELDS_INVALID',
           lambda: w.read_rows(pairs_file(bad, mutation + '.jsonl')))
invalid = root / 'duplicate-key.jsonl'
invalid.write_bytes(b'{"rowid":"a","rowid":"b","text":"x","kind":"query"}\n')
expect('JSON_INVALID', lambda: w.read_rows(invalid))
expect('INPUT_ROW_LIMIT', lambda: w.read_rows(pairs_file(rows(2334), 'too-many.jsonl')))
# Actual main refuses small input before attempting assets/imports; no test-only CLI escape exists.
model = root / 'model'; model.mkdir()
manifest = root / 'manifest.json'; manifest.write_text('{}', encoding='utf-8')
args = ['--model-dir', str(model), '--manifest', str(manifest), '--manifest-sha256', '0' * 64,
        '--input', str(root / 'small.jsonl'), '--output-dir', str(root / 'small-output'), '--device', 'cpu']
with contextlib.redirect_stdout(io.StringIO()) as output: code = w.main(args)
assert code == 1 and 'EXPERIMENT_INPUT_COUNT_MISMATCH' in output.getvalue()
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(json.dumps(report))
`);
  assert.equal(r.rows, 2333); assert.equal(r.passageRows, 2033); assert.equal(r.queryRows, 300);
});

test('official five-file manifest pins identity; wrong revision, modified hashes and extra assets fail before loading', () => {
  const r = mechanism('manifest-pins', String.raw`
model = root / 'model'; model.mkdir()
value = {'format': 'memory-qwen-artifacts-v1', 'modelId': w.MODEL_ID, 'revision': w.MODEL_REVISION,
         'files': [{'path': name, 'bytes': size, 'sha256': digest} for name, (size, digest) in w.PINNED_ARTIFACTS.items()]}
def manifest(candidate, name):
    path = root / name
    path.write_text(json.dumps(candidate), encoding='utf-8')
    return path, hashlib.sha256(path.read_bytes()).hexdigest()
p, digest = manifest(value, 'manifest.json')
expect('MANIFEST_HASH_MISMATCH', lambda: w.verify_artifacts(model, p, '0' * 64))
p2, d2 = manifest(dict(value, revision='main'), 'mutable.json')
expect('MANIFEST_REVISION_INVALID', lambda: w.verify_artifacts(model, p2, d2))
changed = json.loads(json.dumps(value)); changed['files'][0]['sha256'] = '0' * 64
p3, d3 = manifest(changed, 'wrong-pin.json')
expect('OFFICIAL_ARTIFACT_PIN_MISMATCH', lambda: w.verify_artifacts(model, p3, d3))
for name in w.ARTIFACT_NAMES: (model / name).write_bytes(b'NOT_MODEL_ASSETS')
expect('ARTIFACT_HASH_MISMATCH', lambda: w.verify_artifacts(model, p, digest))
(model / 'special_tokens_map.json').write_text('{}', encoding='utf-8')
expect('MODEL_DIRECTORY_NOT_EXACT', lambda: w.verify_artifacts(model, p, digest))
assert len(w.ARTIFACT_NAMES) == 5 and 'config_sentence_transformers.json' in w.ARTIFACT_NAMES
assert w.PINNED_ARTIFACTS['model.safetensors'][0] > 1024 ** 3
assert w.file_digest.__defaults__ == (2 * 1024 ** 3,)
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(json.dumps({'model': w.MODEL_ID, 'revision': w.MODEL_REVISION, 'files': value['files']}))
`);
  assert.equal(r.files.length, 5); assert.equal(r.revision, '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3');
});
test('CPU tensors use last mask-one position then prefix384 before float32 normalization', () => {
  const r = mechanism('pool-numerics', String.raw`
torch = cpu()
hidden = torch.full((2, 4, 1024), float('nan'), dtype=torch.float16)
mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
for row, last in ((0, 3), (1, 1)):
    hidden[row, last] = 100
    hidden[row, last, :384] = 0
    hidden[row, last, :2] = torch.tensor([3, 4], dtype=torch.float16)
values = w.pool_and_normalize(hidden, mask)
assert values.dtype == torch.float32 and tuple(values.shape) == (2, 384)
assert torch.allclose(values[:, :2], torch.tensor([[.6, .8], [.6, .8]]), atol=1e-7)
assert torch.allclose(values.norm(dim=1), torch.ones(2), atol=1e-7)
expect('ATTENTION_MASK_INVALID', lambda: w.pool_and_normalize(hidden, torch.zeros_like(mask)))
expect('MODEL_SHAPE_INVALID', lambda: w.pool_and_normalize(hidden[:, :, :384], mask))
bad = hidden.clone(); bad[0, 3, 0] = float('inf')
expect('EMBEDDING_NUMERIC_INVALID', lambda: w.pool_and_normalize(bad, mask))
zero = hidden.clone(); zero[0, 3, :384] = 0
expect('EMBEDDING_NUMERIC_INVALID', lambda: w.pool_and_normalize(zero, mask))
print(json.dumps({'first': values[:, :2].tolist(), 'device': str(values.device), 'dtype': str(values.dtype)}))
`);
  assert.equal(r.device, 'cpu'); assert.equal(r.dtype, 'torch.float32');
  assert.ok(Math.abs(r.first[0][0] - 0.6) < 1e-6);
});

test('2333 rows produce exactly 292 forward batches and ordered rowids with complete truncation accounting', () => {
  const r = mechanism('finite-batching', String.raw`
torch = cpu()
values = rows(); values[0]['text'] = 'OVERLONG'; values[2033]['text'] = '質問原文'
tokenizer, progress, sizes = SyntheticTokenizer(), w.new_progress(), []
def forward(encoded):
    sizes.append(len(encoded['attention_mask']))
    return synthetic_forward(encoded)
path = root / 'output.jsonl'
with path.open('x', encoding='utf-8') as stream:
    w.write_batches(values, tokenizer, forward, w.QUERY_PROMPT, stream, progress, time.perf_counter() + 60)
result = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
assert [row['rowid'] for row in result] == [row['rowid'] for row in values]
assert all(set(row) == {'rowid', 'embedding'} and len(row['embedding']) == 384 for row in result)
assert sizes == [8] * 291 + [5]
assert progress['truncatedRows'] == 1 and progress['removedTokens'] == 1
assert progress['tokenization'][0] == {'rowid': 'p0', 'kind': 'passage', 'originalTokens': 513,
    'inputTokens': 512, 'removedTokens': 1, 'truncated': True}
seen = [text for texts, kwargs in tokenizer.calls[::2] for text in texts]
assert seen[0] == 'OVERLONG' and seen[2033] == w.QUERY_PROMPT + '質問原文'
assert all(kwargs['add_special_tokens'] is True for _, kwargs in tokenizer.calls)
print(json.dumps({key: progress[key] for key in ('rowsWritten', 'tokenizedRows', 'truncatedRows',
    'forwardBatchesAttempted', 'forwardBatchesCompleted')}))
`);
  assert.equal(r.rowsWritten, 2333); assert.equal(r.tokenizedRows, 2333);
  assert.equal(r.forwardBatchesAttempted, 292); assert.equal(r.forwardBatchesCompleted, 292);
});

test('forward failure and deadline retain completed rows without probing, shrinking or retrying', () => {
  const r = mechanism('bounded-failure', String.raw`
torch = cpu()
progress, calls, tokenizer = w.new_progress(), [], SyntheticTokenizer()
def failure(encoded):
    calls.append(len(encoded['attention_mask']))
    if len(calls) == 2: raise RuntimeError('SYNTHETIC_FAILURE')
    return synthetic_forward(encoded)
path = root / 'partial.jsonl'
try:
    with path.open('x', encoding='utf-8') as stream:
        w.write_batches(rows(20), tokenizer, failure, w.QUERY_PROMPT, stream, progress, time.perf_counter() + 60)
except RuntimeError: pass
else: raise AssertionError('failure swallowed')
assert calls == [8, 8] and len(path.read_text(encoding='utf-8').splitlines()) == 8
assert progress['rowsWritten'] == 8 and progress['forwardBatchesCompleted'] == 1
stopped = w.new_progress()
expect('DEADLINE_EXCEEDED', lambda: w.write_batches(rows(2), tokenizer, failure, w.QUERY_PROMPT,
    io.StringIO(), stopped, time.perf_counter() - 1))
assert stopped['forwardBatchesAttempted'] == 0 and calls == [8, 8]
print(json.dumps({'calls': calls, 'written': progress['rowsWritten'], 'attempted': progress['forwardBatchesAttempted']}))
`);
  assert.deepEqual(r.calls, [8, 8]); assert.equal(r.written, 8); assert.equal(r.attempted, 2);
});

test('real loader call path is local FP16/eager with official prompt and disabled KV cache; CPU never probes CUDA', () => {
  const r = mechanism('loader-contract', String.raw`
torch = cpu(); events = []
model_dir = root / 'fake-model'; model_dir.mkdir()
(model_dir / 'config_sentence_transformers.json').write_text(json.dumps({'prompts': {'query': w.QUERY_PROMPT}}), encoding='utf-8')
output = root / 'run'; output.mkdir()
class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
    def forward(self, input_ids, attention_mask, **kwargs):
        assert kwargs == {'use_cache': False, 'output_attentions': False, 'output_hidden_states': False}
        events.append('forward')
        return types.SimpleNamespace(last_hidden_state=synthetic_forward({'attention_mask': attention_mask})[0])
class TokenizerAPI:
    @staticmethod
    def from_pretrained(path, **kwargs):
        assert kwargs == {'local_files_only': True, 'trust_remote_code': False, 'token': False,
            'use_fast': True, 'padding_side': 'left', 'truncation_side': 'right'}
        events.append('tokenizer.load'); return SyntheticTokenizer()
class ModelAPI:
    @staticmethod
    def from_pretrained(path, **kwargs):
        assert kwargs == {'local_files_only': True, 'trust_remote_code': False, 'token': False,
            'use_safetensors': True, 'dtype': torch.float16, 'attn_implementation': 'eager', 'device_map': None}
        events.append('model.load'); return TinyModel()
sys.modules['transformers'] = types.SimpleNamespace(__version__='SYNTHETIC', AutoModel=ModelAPI, AutoTokenizer=TokenizerAPI)
sys.modules['tokenizers'] = types.SimpleNamespace(__version__='SYNTHETIC')
sys.modules['safetensors'] = types.SimpleNamespace(__version__='SYNTHETIC')
progress = w.new_progress()
w.infer(rows(2), model_dir, output, 'cpu', progress, time.perf_counter() + 60)
assert events == ['tokenizer.load', 'model.load', 'forward']
assert progress['rowsWritten'] == 2 and progress['cudaAllocatorLimitBytes'] is None
print(json.dumps({'events': events, 'rows': progress['rowsWritten'], 'policy': w.frozen_policy('cpu')}))
`);
  assert.equal(r.policy.inferenceDtype, 'float16'); assert.equal(r.policy.allocatorLimitBytes, 3 * 1024 ** 3);
  assert.equal(r.policy.batchSize, 8); assert.equal(r.policy.deadlineSeconds, 600);
});
test('main failure binds full input and worker identity, preserves partial counters and refuses artifact reuse', () => {
  const r = mechanism('failure-receipt', String.raw`
path = pairs_file(rows())
model = root / 'model'; model.mkdir()
manifest = root / 'manifest.json'; manifest.write_text('{}', encoding='utf-8')
manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
# Only asset loading/inference are stubs here; the real main admission/publication/failure path runs.
w.verify_artifacts = lambda *args: {'modelId': w.MODEL_ID, 'revision': w.MODEL_REVISION,
                                    'manifestSha256': manifest_hash, 'scope': 'SYNTHETIC_STUB'}
calls = []
def failed_infer(values, directory, output, device, progress, deadline):
    calls.append('infer')
    progress.update({'rowsWritten': 8, 'forwardBatchesAttempted': 2, 'forwardBatchesCompleted': 1})
    (output / 'embeddings.partial.jsonl').write_text('SYNTHETIC_PARTIAL\n', encoding='utf-8')
    raise RuntimeError('PRIVATE_TEXT_CANARY')
w.infer = failed_infer
args = ['--model-dir', str(model), '--manifest', str(manifest), '--manifest-sha256', manifest_hash,
        '--input', str(path), '--output-dir', str(root / 'output'), '--device', 'cpu', '--batch-size', '8']
with contextlib.redirect_stdout(io.StringIO()) as message: result = w.main(args)
report_path = root / 'output' / 'report.json'
original = report_path.read_bytes(); report = json.loads(original)
assert result == 1 and 'PRIVATE_TEXT_CANARY' not in message.getvalue() and b'PRIVATE_TEXT_CANARY' not in original
assert report['input']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
assert report['workerSha256'] == hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
assert report['model']['manifestSha256'] == manifest_hash
assert report['actual']['unwrittenRows'] == 2325
partial = root / 'output' / 'embeddings.partial.jsonl'
assert report['output'] == {'status': 'PARTIAL', 'path': partial.name, 'bytes': partial.stat().st_size,
                            'sha256': hashlib.sha256(partial.read_bytes()).hexdigest()}
original_digest = w.file_digest
def unavailable(*args): raise OSError('PRIVATE_HASH_ERROR')
w.file_digest = unavailable
assert w.failure_output_identity(root / 'output') == {'status': 'UNKNOWN', 'path': partial.name}
w.file_digest = original_digest
assert json.loads((root / 'output' / 'INDEX.json').read_text())['state'] == 'FAILED'
with contextlib.redirect_stdout(io.StringIO()): again = w.main(args)
assert again == 1 and calls == ['infer'] and report_path.read_bytes() == original
assert not (root / 'output' / 'embeddings.jsonl').exists()
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(json.dumps({'status': report['status'], 'code': report['code'], 'inputRows': report['input']['rows'],
                  'unwrittenRows': report['actual']['unwrittenRows']}))
`);
  assert.equal(r.status, 'failed'); assert.equal(r.code, 'WORKER_FAILED');
  assert.equal(r.inputRows, 2333); assert.equal(r.unwrittenRows, 2325);
});
test('asset mismatch failure retains observed manifest and every hashed file without claiming verified admission', () => {
  const r = mechanism('asset-failure-receipt', String.raw`
model = root / 'model'; model.mkdir()
for name in w.ARTIFACT_NAMES: (model / name).write_bytes(b'SYNTHETIC_NOT_ASSET')
value = {'format': 'memory-qwen-artifacts-v1', 'modelId': w.MODEL_ID, 'revision': w.MODEL_REVISION,
         'files': [{'path': name, 'bytes': size, 'sha256': digest} for name, (size, digest) in w.PINNED_ARTIFACTS.items()]}
manifest = root / 'manifest.json'; manifest.write_text(json.dumps(value), encoding='utf-8')
manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
args = ['--model-dir', str(model), '--manifest', str(manifest), '--manifest-sha256', manifest_hash,
        '--input', str(pairs_file(rows())), '--output-dir', str(root / 'output'), '--device', 'cpu']
with contextlib.redirect_stdout(io.StringIO()): result = w.main(args)
report = json.loads((root / 'output' / 'report.json').read_text(encoding='utf-8'))
audit = report['assetObservation']
assert result == 1 and report['code'] == 'ARTIFACT_HASH_MISMATCH' and report['model'] is None
assert audit['status'] == 'INCOMPLETE' and audit['manifestHashMatches'] is True
assert audit['manifestSha256Observed'] == audit['manifestSha256Expected'] == manifest_hash
assert {item['path'] for item in audit['files']} == w.ARTIFACT_NAMES
for item in audit['files']:
    assert item['status'] == 'OBSERVED' and item['bytes'] == len(b'SYNTHETIC_NOT_ASSET')
    assert item['sha256'] == hashlib.sha256(b'SYNTHETIC_NOT_ASSET').hexdigest()
assert report['output'] == {'status': 'NOT_CREATED'}
assert report['actual']['forwardBatchesAttempted'] == 0
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(json.dumps({'status': audit['status'], 'filesObserved': len(audit['files']), 'code': report['code']}))
`);
  assert.equal(r.status, 'INCOMPLETE'); assert.equal(r.filesObserved, 5); assert.equal(r.code, 'ARTIFACT_HASH_MISMATCH');
});