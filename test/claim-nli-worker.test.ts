import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { assessClaims } from '../src/cognitive-claim-assessment.ts';
import type { NliLogits } from '../src/cognitive-claim-assessment.ts';

const worker = fileURLToPath(new URL('../scripts/claim-nli-worker.py', import.meta.url));
const python = process.env.CLAIM_NLI_PYTHON ?? 'python';
const prelude = String.raw`
import contextlib, hashlib, importlib.util, json, os, sys, types
from pathlib import Path
spec = importlib.util.spec_from_file_location('claim_worker', sys.argv[1])
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
root = Path(sys.argv[2])
assert 'torch' not in sys.modules and 'transformers' not in sys.modules

class FakeTokenizer:
    def __init__(self): self.calls = []
    def __call__(self, premises, hypotheses, **kwargs):
        self.calls.append((premises, hypotheses, kwargs))
        values = []
        for p, h in zip(premises, hypotheses, strict=True):
            a, b = [11] * len(p), [22] * len(h)
            if kwargs.get('truncation'):
                while len(a) + len(b) + 3 > kwargs['max_length']:
                    (a if len(a) > len(b) else b).pop()
            values.append([101] + a + [102] + b + [102])
        width = max(map(len, values)) if kwargs.get('padding') else None
        masks = [[1] * len(v) + ([0] * (width - len(v)) if width else []) for v in values]
        ids = [v + ([0] * (width - len(v)) if width else []) for v in values]
        result = {'input_ids': ids}
        if kwargs.get('return_attention_mask'): result['attention_mask'] = masks
        return result

def assets():
    folder = root / 'fake-model'
    folder.mkdir()
    config = {'model_type': 'deberta-v2', 'id2label': {'0': 'entailment', '1': 'neutral', '2': 'contradiction'}}
    (folder / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    (folder / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
    (folder / 'model.safetensors').write_bytes(b'SYNTHETIC_NOT_MODEL_WEIGHTS')
    value = {'version': 1, 'modelId': w.MODEL_ID, 'revision': w.MODEL_REVISION, 'localDirectory': 'fake-model',
             'files': {p.name: w.file_hash(p) for p in folder.iterdir()}}
    path = root / 'manifest.json'
    path.write_text(json.dumps(value), encoding='utf-8')
    return path, value, folder

def write_pairs(rows, name='pairs.jsonl'):
    path = root / name
    path.write_text(''.join(w.canonical(row) + '\n' for row in rows), encoding='utf-8')
    return path
`;
function mechanism(name: string, body: string): any {
  const directory = mkdtempSync(join(tmpdir(), 'claim-nli-worker-'));
  writeFileSync(join(directory, 'INDEX'), JSON.stringify({ name, scope: 'Synthetic parser/tokenizer/forward stubs only; no real HF/model/GPU' }) + '\n', { flag: 'wx' });
  const result = spawnSync(python, ['-B', '-c', prelude + '\n' + body, worker, directory], {
    cwd: directory, encoding: 'utf8', timeout: 20000,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONIOENCODING: 'utf-8', HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1' },
  });
  writeFileSync(join(directory, 'result.json'), JSON.stringify({ status: result.status, signal: result.signal,
    stdout: result.stdout, stderr: result.stderr, error: result.error?.message ?? null }, null, 2), { flag: 'wx' });
  assert.equal(result.status, 0, result.stderr + (result.error?.message ?? ''));
  return JSON.parse(result.stdout);
}

test('explicit candidate loader arguments and all emitted model keys bind the same adapter SHA', () => {
  const r = mechanism('candidate-identity-plumbing', String.raw`
manifest, _, _ = assets()
args = types.SimpleNamespace(manifest=manifest, input=write_pairs([{'id':'p','premise':'ab','hypothesis':'cd'}]),
    output=root/'candidate.jsonl', report=root/'candidate-report.json', device='cpu', max_length=512,
    batch_size=1, max_pairs=1, cpu_threads=1, adapter=root/'synthetic-adapter.pt', adapter_sha256='a'*64)
calls = []
def loader(directory, weights, device, max_length, cpu_threads, **kwargs):
    calls.append(kwargs)
    assert kwargs['adapter_path'] == args.adapter and kwargs['adapter_sha256'] == 'a'*64
    assert kwargs['base_assets_sha256'] == w.load_manifest(manifest)[2]
    return FakeTokenizer(), lambda encoded: [[4,0,0]], [0,1,2], {'tokenizerClass':'FakeTokenizer'}
code, report = w.run_job(args, loader)
row = json.loads(args.output.read_text(encoding='utf-8'))
assert code == 0 and len(calls) == 1 and report['adapterSha256'] == 'a'*64
assert report['modelKey'].endswith(';adapter=' + 'a'*64)
assert row['modelKey'] == report['modelKey'] == row['scoreBinding']['nliModelKey']
assert 'torch' not in sys.modules
print(w.canonical({'status': report['status'], 'adapter': report['adapterSha256']}))
`);
  assert.equal(r.status, 'COMPLETE'); assert.equal(r.adapter, 'a'.repeat(64));
});

test('half-specified or malformed candidate options fail before invoking any loader', () => {
  const r = mechanism('candidate-option-refusal', String.raw`
manifest, _, _ = assets()
source = write_pairs([{'id':'p','premise':'a','hypothesis':'b'}])
calls = []
for index, options in enumerate([{'adapter':root/'candidate.pt'}, {'adapter_sha256':'a'*64},
                                {'adapter':root/'candidate.pt','adapter_sha256':'bad'}]):
    args = types.SimpleNamespace(manifest=manifest, input=source, output=root/('bad-'+str(index)+'.jsonl'),
        report=root/('bad-'+str(index)+'.json'), device='cpu', max_length=512, batch_size=1, max_pairs=1, cpu_threads=1, **options)
    code, report = w.run_job(args, lambda *a, **k: calls.append('unexpected'))
    assert code == 1 and report['status'] == 'FAILED' and args.output.read_bytes() == b''
assert not calls and 'torch' not in sys.modules
print(w.canonical({'refused':3}))
`);
  assert.equal(r.refused, 3);
});

test('original ordered Unicode pair is hashed exactly; gold fields and duplicate IDs never enter the worker', () => {
  const r = mechanism('pair-binding', String.raw`
premise, hypothesis = '猫🐈は青くない。\n第二行', '蓝色の猫ではない。'
row = {'id': 'pair-one', 'premise': premise, 'hypothesis': hypothesis}
assert w.load_requests(write_pairs([row])) == [row]
for rows in ([dict(row, gold='support')], [dict(row, family='hidden')], [row, row]):
    path = write_pairs(rows, 'invalid.jsonl')
    try: w.load_requests(path)
    except ValueError: pass
    else: raise AssertionError('invalid input accepted')
# Core limits use UTF-16 code units, including surrogate pairs.
try: w.load_requests(write_pairs([dict(row, hypothesis='🐈' * 2049)], 'too-long.jsonl'))
except ValueError: pass
else: raise AssertionError('UTF16 bound lost')
print(w.canonical({'premise': premise, 'hypothesis': hypothesis, 'hash': w.pair_hash(premise, hypothesis),
                   'reversed': w.pair_hash(hypothesis, premise)}))
`);
  const expected = createHash('sha256').update(JSON.stringify([r.premise, r.hypothesis]), 'utf8').digest('hex');
  assert.equal(r.hash, expected); assert.notEqual(r.hash, r.reversed);
});

test('actual config label order controls raw logits; nonfinite and wrong-size outputs fail', () => {
  const r = mechanism('label-order', String.raw`
order = w.label_order({'0': 'contradiction', '1': 'entailment', '2': 'neutral'})
values = w.ordered_logits([[7, 1.25, -0.5]], order, 1)
for bad in ([[float('nan'), 0, 1]], [[0, 1]], [[True, 0, 1]]):
    try: w.ordered_logits(bad, order, 1)
    except ValueError: pass
    else: raise AssertionError('invalid logits accepted')
try: w.label_order({'0': 'LABEL_0', '1': 'LABEL_1', '2': 'LABEL_2'})
except ValueError: pass
else: raise AssertionError('model name substituted for labels')
print(w.canonical({'order': order, 'values': values}))
`);
  assert.deepEqual(r.order, [1, 2, 0]); assert.deepEqual(r.values, [[1.25, -0.5, 7]]);
});

test('512 boundary and padded batch count actual truncation; truncated full evidence receives no logits', () => {
  const r = mechanism('truncation-consumer', String.raw`
rows = [{'id': 'exact', 'premise': 'a' * 477, 'hypothesis': 'b' * 32},
        {'id': 'over', 'premise': 'a' * 478, 'hypothesis': 'b' * 32},
        {'id': 'short', 'premise': '猫', 'hypothesis': '犬'}]
tokenizer, calls = FakeTokenizer(), []
def forward(inputs):
    calls.append(inputs)
    return [[0.1, -0.2, 7.0] for _ in inputs['input_ids']]
report = w.empty_report()
result = w.score_batch(tokenizer, forward, rows, 512, 'synthetic-numeric-model', [0, 1, 2], report)
assert len(calls) == 1 and len(calls[0]['input_ids']) == 2
assert all(set(call[2]).isdisjoint({'id', 'gold', 'family', 'split'}) for call in tokenizer.calls)
print(w.canonical({'rows': result, 'report': report, 'forwardMasks': [sum(v) for v in calls[0]['attention_mask']]}))
`);
  assert.deepEqual(r.forwardMasks, [512, 5]); assert.equal(r.report.truncatedPairs, 1); assert.equal(r.report.removedTokens, 1);
  assert.equal(r.rows[0].tokenization.truncated, false); assert.equal(r.rows[1].logits, null);
  assert.equal(r.rows[1].tokenization.originalPairTokens, 513); assert.equal(r.rows[1].tokenization.inputTokens, 512);
  assert.equal(r.rows[1].status, 'TRUNCATED_NOT_SCORED'); assert.equal(r.rows[2].tokenization.inputTokens, 5);
  // New producer-to-existing-kernel contract check; the old 14/2 suite is not executed.
  for (const row of r.rows) {
    const result = assessClaims({ claims: [{ id: row.id, text: row.claimText, language: 'synthetic', evidence: [{
      sourceRef: { id: 'source-' + row.id, revision: 1 }, sourceText: row.evidenceText, exactText: row.evidenceText,
      range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(row.evidenceText) },
      nliLogits: row.logits as NliLogits | null, scoreBinding: row.scoreBinding,
      claimEmbedding: null, evidenceEmbedding: null, missing: { nli: row.missing.nli, embedding: true },
    }] }], calibration: { modelKey: row.modelKey, temperature: 1 } })[0]!;
    assert.equal(result.classification, row.logits === null ? 'uncertain' : 'contradiction');
  }
});

test('local manifest pins exact revision and every visible asset before any model import', () => {
  const r = mechanism('manifest', String.raw`
path, value, folder = assets()
manifest, directory, digest, weights = w.load_manifest(path)
assert directory == folder and weights == 'safetensors'
assert digest == hashlib.sha256(w.canonical(sorted(value['files'].items())).encode('utf-8')).hexdigest()
for revision in ('main', '0' * 40):
    candidate = root / ('revision-' + revision + '.json')
    candidate.write_text(json.dumps(dict(value, revision=revision)), encoding='utf-8')
    try: w.load_manifest(candidate)
    except ValueError as error: assert str(error) == 'IMMUTABLE_MODEL_REVISION_REQUIRED'
    else: raise AssertionError('mutable or different revision accepted')
# HF metadata does not enter the loadable asset set.
(folder / '.cache').mkdir()
(folder / '.cache' / 'metadata').write_text('SYNTHETIC', encoding='utf-8')
assert w.load_manifest(path)[2] == digest
(folder / 'config.json').write_text('{}', encoding='utf-8')
try: w.load_manifest(path)
except ValueError as error: assert str(error).startswith('LOCAL_ASSET_DIGEST_MISMATCH:')
else: raise AssertionError('changed bytes accepted')
(folder / 'extra.json').write_text('{}', encoding='utf-8')
try: w.load_manifest(path)
except ValueError as error: assert str(error) == 'LOCAL_ASSET_SET_MISMATCH'
else: raise AssertionError('unlisted visible file accepted')
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(w.canonical({'revision': manifest['revision'], 'digest': digest, 'weights': weights}))
`);
  assert.equal(r.revision, '8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c');
  assert.match(r.digest, /^[a-f0-9]{64}$/); assert.equal(r.weights, 'safetensors');
});

test('real loader code selects explicit device, local HF APIs, config labels and inference mode without fallback', () => {
  const r = mechanism('loader-call-contract', String.raw`
events = []
def forbidden_probe(): raise AssertionError('CPU request probed CUDA')
def device(name):
    events.append(['device', name])
    return types.SimpleNamespace(type=name)
def tensor(values, **kwargs):
    assert kwargs['dtype'] == 'long' and kwargs['device'].type == 'cpu'
    return values
class FakeTensor:
    def float(self): return self
    def cpu(self): return self
    def tolist(self): return [[7.0, 1.25, -0.5]]
class FakeModel:
    def __init__(self):
        self.config = types.SimpleNamespace(model_type='deberta-v2', num_labels=3, max_position_embeddings=512,
                                           id2label={0: 'contradiction', 1: 'entailment', 2: 'neutral'})
        self.location = types.SimpleNamespace(type='cpu')
    def to(self, target):
        self.location = target
        events.append(['model.to', target.type])
        return self
    def eval(self): events.append(['model.eval']); return self
    def parameters(self): yield types.SimpleNamespace(device=self.location)
    def __call__(self, **inputs):
        events.append(['forward', sorted(inputs)])
        return types.SimpleNamespace(logits=FakeTensor())
class TokenizerAPI:
    @staticmethod
    def from_pretrained(directory, **kwargs):
        events.append(['tokenizer.load', kwargs])
        assert kwargs == {'local_files_only': True, 'trust_remote_code': False, 'use_fast': True}
        return FakeTokenizer()
class ModelAPI:
    @staticmethod
    def from_pretrained(directory, **kwargs):
        events.append(['model.load', kwargs])
        assert kwargs['local_files_only'] is True and kwargs['trust_remote_code'] is False
        assert kwargs['weights_only'] is True and kwargs['dtype'] == 'float32'
        return FakeModel()
def inference(): events.append(['inference_mode']); return contextlib.nullcontext()
fake_torch = types.SimpleNamespace(__version__='stub-torch', float32='float32', long='long', device=device,
    cuda=types.SimpleNamespace(is_available=forbidden_probe), tensor=tensor, inference_mode=inference,
    set_num_threads=lambda count: events.append(['threads', count]))
sys.modules['torch'] = fake_torch
sys.modules['transformers'] = types.SimpleNamespace(__version__='stub-transformers', AutoTokenizer=TokenizerAPI,
                                                   AutoModelForSequenceClassification=ModelAPI)
tokenizer, forward, order, runtime = w.load_hf(root, 'safetensors', 'cpu', 512, 1)
values = w.ordered_logits(forward({'input_ids': [[1, 2]], 'attention_mask': [[1, 1]]}), order, 1)
assert values == [[1.25, -0.5, 7.0]]
assert ['inference_mode'] in events and ['model.eval'] in events
assert os.environ['HF_HUB_OFFLINE'] == '1' and os.environ['TRANSFORMERS_OFFLINE'] == '1'
w.load_hf(root, 'pytorch', 'cpu', 512, 1)
loads_before = len([e for e in events if e[0] == 'model.load'])
fake_torch.cuda.is_available = lambda: False
try: w.load_hf(root, 'safetensors', 'cuda', 512, 1)
except RuntimeError as error: assert str(error) == 'REQUESTED_CUDA_UNAVAILABLE'
else: raise AssertionError('CUDA silently fell back')
assert len([e for e in events if e[0] == 'model.load']) == loads_before
print(w.canonical({'events': events, 'order': order, 'runtime': runtime}))
`);
  const loads = r.events.filter((e: any[]) => e[0] === 'model.load');
  assert.deepEqual(loads.map((e: any[]) => e[1].use_safetensors), [true, false]);
  assert.deepEqual(r.order, [1, 2, 0]); assert.equal(r.runtime.torch, 'stub-torch');
});
test('finite job preserves every input row and missing-score denominator including an all-truncated batch', () => {
  const r = mechanism('complete-job', String.raw`
manifest, value, folder = assets()
rows = [{'id': 'one', 'premise': 'a', 'hypothesis': 'b'},
        {'id': 'two', 'premise': 'c', 'hypothesis': 'd'},
        {'id': 'over', 'premise': 'x' * 20, 'hypothesis': 'yz'}]
args = types.SimpleNamespace(manifest=manifest, input=write_pairs(rows), output=root / 'scores.jsonl',
    report=root / 'run.json', device='cpu', max_length=8, batch_size=2, max_pairs=4096, cpu_threads=1)
calls = []
def loader(*args):
    calls.append('load')
    def forward(encoded):
        calls.append('forward')
        return [[3, 1, -2] for row in encoded['input_ids']]
    return FakeTokenizer(), forward, [0, 1, 2], {'tokenizerClass': 'FakeTokenizer', 'scope': 'SYNTHETIC'}
code, report = w.run_job(args, loader)
output = [json.loads(line) for line in args.output.read_text(encoding='utf-8').splitlines()]
assert code == 0 and calls == ['load', 'forward']
assert json.loads(args.report.read_text(encoding='utf-8')) == report
assert [row['id'] for row in output] == [row['id'] for row in rows]
assert output[-1]['logits'] is None and output[-1]['missing']['nli'] is True
for row in output:
    assert row['modelKey'] == report['modelKey'] == row['scoreBinding']['nliModelKey']
    assert row['pairSha256'] == w.pair_hash(row['evidenceText'], row['claimText'])
print(w.canonical({'report': report, 'output': output}))
`);
  assert.equal(r.report.status, 'COMPLETE'); assert.equal(r.report.inputPairs, 3);
  assert.equal(r.report.writtenPairs, 3); assert.equal(r.report.scoredPairs, 2); assert.equal(r.report.unwrittenPairs, 0);
  assert.equal(r.report.truncatedPairs, 1); assert.equal(r.report.removedTokens, 17);
  assert.equal(r.report.forwardBatchesAttempted, 1); assert.equal(r.report.forwardBatchesCompleted, 1);
});

test('partial forward failure stops once, retains evidence and refuses reusing outputs before another load', () => {
  const r = mechanism('partial-failure', String.raw`
manifest, value, folder = assets()
rows = [{'id': str(index), 'premise': 'a', 'hypothesis': 'b'} for index in range(3)]
args = types.SimpleNamespace(manifest=manifest, input=write_pairs(rows), output=root / 'scores.jsonl',
    report=root / 'run.json', device='cpu', max_length=512, batch_size=2, max_pairs=4096, cpu_threads=1)
calls = []
def loader(*args):
    calls.append('load')
    def forward(encoded):
        calls.append('forward')
        if calls.count('forward') == 2: raise RuntimeError('SYNTHETIC_FORWARD_FAILURE')
        return [[0, 1, 2] for row in encoded['input_ids']]
    return FakeTokenizer(), forward, [0, 1, 2], {'tokenizerClass': 'FakeTokenizer', 'scope': 'SYNTHETIC'}
code, report = w.run_job(args, loader)
original_output, original_report = args.output.read_bytes(), args.report.read_bytes()
assert code == 1 and calls == ['load', 'forward', 'forward']
assert len(original_output.splitlines()) == 2
try: w.run_job(args, loader)
except FileExistsError: pass
else: raise AssertionError('existing run artifacts overwritten')
assert calls == ['load', 'forward', 'forward']
assert args.output.read_bytes() == original_output and args.report.read_bytes() == original_report
# A separate invalid-manifest attempt must fail before reaching the injected loader.
invalid = root / 'invalid-manifest.json'
invalid.write_text(json.dumps(dict(value, revision='main')), encoding='utf-8')
other = types.SimpleNamespace(**{**vars(args), 'manifest': invalid, 'output': root / 'invalid-output.jsonl',
                                'report': root / 'invalid-report.json'})
invalid_code, invalid_report = w.run_job(other, loader)
assert invalid_code == 1 and invalid_report['stage'] == 'assets'
assert invalid_report['forwardBatchesAttempted'] == 0 and calls == ['load', 'forward', 'forward']
print(w.canonical({'report': report, 'invalid': invalid_report}))
`);
  assert.equal(r.report.status, 'FAILED'); assert.equal(r.report.stage, 'inference');
  assert.equal(r.report.inputPairs, 3); assert.equal(r.report.writtenPairs, 2); assert.equal(r.report.unwrittenPairs, 1);
  assert.equal(r.report.forwardBatchesAttempted, 2); assert.equal(r.report.forwardBatchesCompleted, 1);
  assert.equal(r.report.error, 'SYNTHETIC_FORWARD_FAILURE'); assert.equal(r.invalid.writtenPairs, 0);
});
