import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const worker = fileURLToPath(new URL("../scripts/memory-reranker-worker.py", import.meta.url));
const python = process.env.MEMORY_RERANKER_PYTHON ?? "python";

// The caller binds its approved test root before starting Node. Each child gets
// its own directory; all evidence is retained. No installed ML module is imported.
function synthetic(code: string): void {
  const temporary = mkdtempSync(join(tmpdir(), "memory-reranker-synthetic-"));
  const result = spawnSync(python, ["-I", "-B", "-c", bootstrap, worker], {
    input: fixtures + "\n" + code,
    encoding: "utf8",
    timeout: 30_000,
    maxBuffer: 2 * 1024 * 1024,
    env: { ...process.env, TEMP: temporary, TMP: temporary, TMPDIR: temporary, PYTHONDONTWRITEBYTECODE: "1" },
  });
  assert.ifError(result.error);
  assert.equal(result.signal, null);
  assert.equal(result.status, 0, result.stderr + result.stdout);
}

const bootstrap = String.raw`
import builtins, sys, runpy, types, os
from pathlib import Path
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    root = name.split('.')[0]
    if root in ('torch', 'transformers', 'tokenizers', 'safetensors', 'sentencepiece'):
        module = sys.modules.get(root)
        if not getattr(module, '__synthetic__', False):
            raise AssertionError('real ML import prohibited: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
namespace = runpy.run_path(sys.argv[1], run_name='synthetic_bge_worker')
m = types.SimpleNamespace(**namespace)
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
exec(sys.stdin.buffer.read().decode('utf-8', 'strict'), {'m': m, 'sys': sys, 'types': types, 'Path': Path,
                        'test_root': Path(os.environ['TMPDIR']), 'worker_path': Path(sys.argv[1])})
`;

// These tiny list wrappers implement only the operations the worker calls. They
// are synthetic mechanism fixtures, not a tensor library or real model evidence.
const fixtures = String.raw`
import json, hashlib, math, struct, io, uuid
from contextlib import nullcontext

def expect(code, operation):
    try:
        operation()
    except m.WorkerFailure as exc:
        assert exc.code == code, (exc.code, code)
    else:
        raise AssertionError('expected ' + code)

def deadline():
    return m.Deadline(started=0, clock=lambda: 1)

def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')

def manifest():
    return {'format': m.MANIFEST_FORMAT, 'modelId': m.MODEL_ID, 'revision': m.REVISION,
            'files': [{'path': n, 'bytes': p[0], 'sha256': p[1]} for n, p in m.ARTIFACTS.items()]}

class Tensor:
    def __init__(self, data):
        self.data = data
        self.shape = (len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),)
    def tolist(self): return self.data
    def to(self, device):
        assert device == 'cuda:0'
        return self
    def __getitem__(self, key):
        assert key == (slice(None), 0)
        return Tensor([row[0] for row in self.data])
    def float(self): return Tensor([struct.unpack('f', struct.pack('f', v))[0] for v in self.data])
    def cpu(self): return self

class Tokenizer:
    is_fast = True
    bos_token_id, eos_token_id, pad_token_id = 0, 2, 1
    padding_side = 'left'
    suffix_tokens, prefix_tokens = 40, 80
    merge_boundary = False
    def __init__(self): self.calls = []
    def num_special_tokens_to_add(self, pair):
        assert pair is True
        return 4
    def tokens(self, text):
        if text.startswith('[record_metadata]\n'):
            end = text.index('[/record_metadata]\n\n') + len('[/record_metadata]\n\n')
            body = text[end:]
            count = self.prefix_tokens - (1 if self.merge_boundary and body else 0)
            return list(range(30000, 30000 + count)) + [100 + ord(c) for c in body]
        if '\n\n[time_context]\n' in text:
            query = text.split('\n\n[time_context]\n', 1)[0]
            count = self.suffix_tokens - (1 if self.merge_boundary and query else 0)
            return [100 + ord(c) for c in query] + list(range(20000, 20000 + count))
        return [100 + ord(c) for c in text]
    def __call__(self, first, second=None, **kwargs):
        self.calls.append((first, second, dict(kwargs)))
        assert kwargs['truncation'] is False
        assert kwargs['return_token_type_ids'] is False
        if isinstance(first, list):
            assert self.padding_side == 'right' and kwargs['padding'] == 'max_length'
            assert kwargs['max_length'] == 1024 and kwargs['return_tensors'] == 'pt'
            ids = [[0] + self.tokens(q) + [2, 2] + self.tokens(d) + [2] for q, d in zip(first, second)]
            return {'input_ids': Tensor([r + [1] * (1024 - len(r)) for r in ids]),
                    'attention_mask': Tensor([[1] * len(r) + [0] * (1024 - len(r)) for r in ids])}
        ids = self.tokens(first)
        if second is not None:
            assert kwargs['add_special_tokens'] is True
            ids = [0] + ids + [2, 2] + self.tokens(second) + [2]
        else:
            assert kwargs['add_special_tokens'] is False
        result = {'input_ids': ids}
        if kwargs.get('return_offsets_mapping'):
            result['offset_mapping'] = [(i, i + 1) for i in range(len(first))]
        return result

def prepared(tokenizer=None, query='question', body='evidence', **changes):
    values = dict(kind='event', as_of='2026-12-31', created_at='2026-01-02T03:04:05.006Z',
                  valid_from=None, valid_to=None, deadline=deadline())
    values.update(changes)
    return m.prepare_text(tokenizer or Tokenizer(), query, body, **values)

def native(tokenizer=None, mode='normal', fail_on=1, loading_info=m.MISSING):
    tok = tokenizer or Tokenizer()
    if loading_info is m.MISSING:
        loading_info = {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}
    calls, loading, fractions, resets = [], [], [], []
    torch = types.ModuleType('torch')
    torch.__synthetic__ = True
    torch.float16 = 'synthetic-float16'
    torch.inference_mode = nullcontext
    torch.isfinite = lambda logits: types.SimpleNamespace(all=lambda: types.SimpleNamespace(
        item=lambda: all(math.isfinite(v) for row in logits.data for v in (row if isinstance(row, list) else [row]))))
    torch.cuda = types.SimpleNamespace(is_available=lambda: True,
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=8 * 1024**3),
        set_per_process_memory_fraction=lambda fraction, device: fractions.append((fraction, device)),
        reset_peak_memory_stats=lambda device: resets.append(device),
        max_memory_allocated=lambda device: 1000, max_memory_reserved=lambda device: 2000)
    parameter = types.SimpleNamespace(numel=lambda: m.PARAMETER_COUNT, dtype=torch.float16,
                                     device=types.SimpleNamespace(type='cpu', index=None))
    class Model:
        training = True
        config = types.SimpleNamespace(model_type='xlm-roberta', num_labels=1,
            architectures=['XLMRobertaForSequenceClassification'], max_position_embeddings=8194,
            hidden_size=1024, num_hidden_layers=24, _attn_implementation='eager',
            bos_token_id=0, eos_token_id=2, pad_token_id=1, _name_or_path='BAAI/bge-m3')
        def parameters(self): return iter([parameter])
        def buffers(self): return iter([])
        def to(self, device):
            assert device == 'cuda:0'
            parameter.device = types.SimpleNamespace(type='cuda', index=0)
            return self
        def eval(self):
            self.training = False
            return self
        def __call__(self, **kwargs):
            assert set(kwargs) == {'input_ids', 'attention_mask', 'return_dict'}
            assert kwargs['return_dict'] is True
            calls.append(kwargs)
            n = kwargs['input_ids'].shape[0]
            if mode == 'oom' and len(calls) == fail_on: raise RuntimeError('synthetic OOM')
            if mode == 'shape': return types.SimpleNamespace(logits=Tensor([0.25] * n))
            if mode == 'nan': return types.SimpleNamespace(logits=Tensor([[float('nan')]] * n))
            return types.SimpleNamespace(logits=Tensor([[len(calls) + i / 4] for i in range(n)]))
    model = Model()
    transformers = types.ModuleType('transformers')
    transformers.__synthetic__ = True
    def load_tokenizer(path, **kwargs):
        loading.append(('tokenizer', path, kwargs))
        return tok
    def load_model(path, **kwargs):
        loading.append(('model', path, kwargs))
        return model, loading_info
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=load_tokenizer)
    transformers.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=load_model)
    sys.modules['torch'], sys.modules['transformers'] = torch, transformers
    return types.SimpleNamespace(tokenizer=tok, model=model, torch=torch, calls=calls,
                                 loading=loading, fractions=fractions, resets=resets)

def pair(index=0, **changes):
    row = dict(pairId='', queryId='q-' + str(index), memoryId='m-' + str(index), revision=1,
               queryText='question', asOf='2026-12-31', statement='body', kind='episode',
               createdAt='2026-01-02T03:04:05.006Z', validFrom=None, validTo=None)
    row.update(changes)
    row['pairId'] = hashlib.sha256(packed([row['queryId'], row['memoryId'], row['revision']])).hexdigest()
    return row

def job(rows, fixture=None, **changes):
    fixture = fixture or native()
    folder = test_root / uuid.uuid4().hex
    folder.mkdir()
    source = folder / 'pairs.jsonl'
    data = b''.join(packed(row) + b'\n' for row in rows)
    source.write_bytes(data)
    args = types.SimpleNamespace(model_root=str(folder / 'synthetic-model'), manifest=str(folder / 'unused-manifest'),
        manifest_sha256='a' * 64, input=str(source), input_sha256=hashlib.sha256(data).hexdigest(),
        output_dir=str(folder / 'output'))
    for key, value in changes.items(): setattr(args, key, value)
    # Deliberately bypass artifact acceptance ONLY for orchestration tests. The
    # separate manifest/hash tests never substitute the real five asset pins.
    scope = m.run_job.__globals__
    original = scope['verify_artifacts']
    scope['verify_artifacts'] = lambda asset_dir, *_args: Path(asset_dir)
    try:
        report = m.run_job(args, deadline())
    finally:
        scope['verify_artifacts'] = original
    output = Path(args.output_dir)
    scores = [json.loads(line) for line in (output / 'scores.jsonl').read_bytes().splitlines()] if (output / 'scores.jsonl').exists() else []
    return report, scores, args, fixture
`;

test("BGE pins accept the >2GiB declaration; streaming hashes actual bounded bytes", () => {
  synthetic(String.raw`
data = packed(manifest())
assert m.validate_manifest_bytes(data, hashlib.sha256(data).hexdigest())['files'][-1]['bytes'] == 2271071852
expect('MANIFEST_SHA256_MISMATCH', lambda: m.validate_manifest_bytes(data, '0' * 64))
for mutation, code in [
    (lambda x: x.update(extra=1), 'MANIFEST_KEYS'),
    (lambda x: x.update(modelId='other'), 'MODEL_IDENTITY'),
    (lambda x: x['files'].pop(), 'ARTIFACT_LIST'),
    (lambda x: x['files'][0].update(path='../config.json'), 'ARTIFACT_PATH'),
    (lambda x: x['files'][0].update(bytes=True), 'ARTIFACT_PIN'),
    (lambda x: x['files'][0].update(extra=1), 'ARTIFACT_KEYS'),
    (lambda x: x['files'].__setitem__(1, dict(x['files'][0])), 'DUPLICATE_ARTIFACT'),
]:
    value = manifest(); mutation(value); raw = packed(value)
    expect(code, lambda: m.validate_manifest_bytes(raw, hashlib.sha256(raw).hexdigest()))
duplicate = data.replace(b'"format":', b'"format":"ignored","format":', 1)
expect('DUPLICATE_JSON_KEY', lambda: m.validate_manifest_bytes(duplicate, hashlib.sha256(duplicate).hexdigest()))
payload = b'bounded synthetic bytes' * 100000
class ObservedStream(io.BytesIO):
    def __init__(self, data): super().__init__(data); self.requests = []
    def read(self, n): self.requests.append(n); return super().read(n)
stream = ObservedStream(payload)
assert m.hash_stream(stream, len(payload), deadline()) == {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
assert max(stream.requests) <= 1024 * 1024 and min(stream.requests) > 0
expect('ARTIFACT_SIZE_MISMATCH', lambda: m.hash_stream(io.BytesIO(b'ab'), 1, deadline()))
large_declared = ObservedStream(b'')
expect('ARTIFACT_SIZE_MISMATCH', lambda: m.hash_stream(large_declared, 2271071852, deadline()))
assert large_declared.requests == [1024 * 1024]
for extra in ('adapter_config.json', 'unlisted.json', 'nested'):
    folder = test_root / uuid.uuid4().hex; folder.mkdir()
    for name in m.ARTIFACTS: (folder / name).write_bytes(b'synthetic-not-real-asset')
    (folder / 'manifest.json').write_bytes(data)
    if extra == 'nested': (folder / extra).mkdir()
    else: (folder / extra).write_bytes(b'{}')
    expect('ASSET_DIRECTORY_CONTENTS', lambda: m.verify_artifacts(folder, folder / 'manifest.json', hashlib.sha256(data).hexdigest(), deadline(), {}))
`);
});

test("exact template/date binding, independent metadata counts, shared Unicode offset prefix", () => {
  synthetic(String.raw`
assert hashlib.sha256(packed(m.TEMPLATES)).hexdigest() == m.TEMPLATE_SHA256
assert m.utc_text('2026-12-31') == '2026-12-31T00:00:00.000Z'
assert m.utc_text('2026-01-02T04:04:05.006+01:00') == '2026-01-02T03:04:05.006Z'
expect('INVALID_TIME', lambda: m.utc_text('2026-02-30'))
cq, cd, prefix = m.context_text('{bodyWindow}', '{asOf}', '"事件"', '2026-12-31', None, None, None)
assert cq.startswith('{bodyWindow}\n\n[time_context]\nasOf="2026-12-31T00:00:00.000Z"\n')
assert cd.endswith('\n\n{asOf}') and 'createdAt=null\n' in prefix
assert 'kind="\\"事件\\""\n' in prefix
class OverlapTokenizer(Tokenizer):
    def tokens(self, text):
        if '🙂' in text:
            return [n for c in text for n in ([90, 91, 92] if c == '🙂' else [100 + ord(c)])]
        return super().tokens(text)
    def __call__(self, first, second=None, **kwargs):
        result = super().__call__(first, second, **kwargs)
        if kwargs.get('return_offsets_mapping') and '🙂' in first:
            result['input_ids'] = [100 + ord('é')] * 383 + [90, 91, 92] + [100 + ord(c) for c in 'tail']
            result['offset_mapping'] = [(i, i+1) for i in range(383)] + [(383, 384)] * 3 + [(i, i+1) for i in range(384, 388)]
        return result
p = prepared(OverlapTokenizer(), body='é' * 383 + '🙂tail')
assert p['reason'] == 'BODY_WINDOW_RETOKENIZATION_BUDGET', p
window = p['report']['window']
assert window['charEnd'] == 384 and window['byteEnd'] == 770 and window['truncated'] is True
assert window['tokens']['value'] == 386
assert p['report']['body']['tokens']['value'] == 390
p = prepared(body='é' * 384 + '🙂tail')
assert p['status'] == 'READY', p
assert p['report']['window']['charEnd'] == 384 and p['report']['window']['byteEnd'] == 768
assert p['texts']['raw']['document'] == 'é' * 384
assert p['texts']['context']['document'].endswith('\n\n' + 'é' * 384)
tok = Tokenizer(); tok.merge_boundary = True
p = prepared(tok)
assert p['status'] == 'READY'
counts = p['report']['arms']['context']
assert counts['queryMetadataTokens']['value'] == 40
assert counts['documentMetadataTokens']['value'] == 80
assert counts['queryTokens']['value'] != p['report']['query']['tokens']['value'] + 40
assert counts['documentTokens']['value'] != p['report']['window']['tokens']['value'] + 80
`);
});

test("query, metadata, retokenization budgets reject without truncation or a replacement window", () => {
  synthetic(String.raw`
p = prepared(query='q' * 385)
assert p['reason'] == 'RAW_QUERY_BUDGET' and p['report']['query']['tokens']['value'] == 385
assert p['report']['body']['tokens']['value'] == 8
tok = Tokenizer(); tok.prefix_tokens = 557
p = prepared(tok)
assert p['reason'] == 'CONTEXT_DOCUMENT_BUDGET'
assert p['report']['arms']['context']['documentTokens']['value'] == 565
assert p['report']['window']['truncated'] is False
tok = Tokenizer(); tok.suffix_tokens = 465
assert prepared(tok)['reason'] == 'CONTEXT_QUERY_BUDGET'
class TailTokenizer(Tokenizer):
    def tokens(self, text):
        if text == 'x' * 384: return [100] * 385
        return super().tokens(text)
tok = TailTokenizer()
p = prepared(tok, body='x' * 385)
assert p['reason'] == 'BODY_WINDOW_RETOKENIZATION_BUDGET'
assert p['report']['window']['charEnd'] == 384 and p['report']['window']['tokens']['value'] == 385
assert all(call[0] != 'x' * 383 for call in tok.calls)
empty = prepared(body='')
assert empty['status'] == 'READY' and empty['report']['body']['state'] == 'EMPTY'
assert empty['report']['body']['tokens'] == {'state':'COMPUTED', 'value':0}
missing = prepared(body=m.MISSING)
assert missing['reason'] == 'BODY_MISSING' and missing['report']['body']['bytes'] is None
assert missing['report']['body']['tokens']['value'] is None
class BrokenTokenizer(Tokenizer):
    def tokens(self, text):
        if text == 'evidence': raise RuntimeError('synthetic tokenizer failure')
        return super().tokens(text)
p = prepared(BrokenTokenizer())
assert p['reason'] == 'PREPARATION_FAILED'
assert p['report']['body']['tokens'] == {'state':'FAILED', 'value':None}
assert p['report']['query']['tokens']['value'] == 8
`);
});

test("lazy native API uses fixed local flags and exact model/logit/device checks", () => {
  synthetic(String.raw`
fake = native()
runtime = m.load_native_model('synthetic-only', deadline(), {})
assert fake.fractions == [(3/8, 0)] and fake.resets == [0]
assert fake.loading[0][2] == dict(use_fast=True, from_slow=False, local_files_only=True, trust_remote_code=False, token=False)
assert fake.loading[1][2] == dict(dtype=fake.torch.float16, use_safetensors=True, local_files_only=True,
    trust_remote_code=False, token=False, attn_implementation='eager', output_loading_info=True)
assert fake.tokenizer.padding_side == 'right'
p = prepared(fake.tokenizer)
assert runtime.score([p['texts']['raw'], p['texts']['raw']]) == [1.0, 1.25]
assert runtime.stats == dict(forwardCalls=1, forwardReturns=1, batchSizes=[2], scoredPairs=2, controlForwardCalls=0)
assert runtime.last_padding == [1024 - len(p['texts']['raw']['ids'])] * 2
for mode, code in [('shape', 'LOGIT_SHAPE'), ('nan', 'NONFINITE_LOGIT')]:
    fake = native(mode=mode); runtime = m.load_native_model('synthetic-only', deadline(), {})
    p = prepared(fake.tokenizer)
    expect(code, lambda: runtime.score([p['texts']['raw']]))
    expect('WORKER_STOPPED', lambda: runtime.score([p['texts']['raw']]))
    assert len(fake.calls) == 1 and runtime.stats['batchSizes'] == [1]
fake = native(); fake.model.config.num_labels = 2
expect('MODEL_CONFIGURATION', lambda: m.load_native_model('synthetic-only', deadline(), {}))
fake = native(); fake.model.parameters().__next__().dtype = 'wrong'
expect('MODEL_PARAMETERS', lambda: m.load_native_model('synthetic-only', deadline(), {}))
fake = native(); fake.torch.cuda.is_available = lambda: False
expect('CUDA_UNAVAILABLE', lambda: m.load_native_model('synthetic-only', deadline(), {}))
assert fake.loading == []
expect('HARDWALL_EXCEEDED', lambda: m.load_native_model('synthetic-only', m.Deadline(started=0, clock=lambda:1800), {}))
`);
});

test("native loading-info accepts legacy lists and Transformers 5.8 empty key sets", () => {
  synthetic(String.raw`
keys = ('missing_keys', 'unexpected_keys', 'mismatched_keys')
for containers in ((list, list, list), (set, set, set), (list, set, list)):
    info = {key: container() for key, container in zip(keys, containers)}
    info['error_msgs'] = []
    fake = native(loading_info=info)
    progress = {}
    runtime = m.load_native_model('synthetic-only', deadline(), progress)
    assert progress['model'] == 'LOADED' and progress['tokenizer'] == 'LOADED'
    assert len(fake.loading) == 2 and fake.calls == []
    assert fake.loading[1][2] == dict(dtype=fake.torch.float16, use_safetensors=True, local_files_only=True,
        trust_remote_code=False, token=False, attn_implementation='eager', output_loading_info=True)
    p = prepared(fake.tokenizer)
    assert runtime.score([p['texts']['raw']]) == [1.0]
    assert runtime.stats == dict(forwardCalls=1, forwardReturns=1, batchSizes=[1], scoredPairs=1, controlForwardCalls=0)
`);
});

test("native loading-info rejects incomplete, nonempty or inexact containers before forward", () => {
  synthetic(String.raw`
keys = ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
def valid_info():
    return {key: ([] if key == 'error_msgs' else set()) for key in keys}
def rejected(info):
    fake = native(loading_info=info)
    progress = {}
    expect('MODEL_LOADING_INFO', lambda: m.load_native_model('synthetic-only', deadline(), progress))
    assert len(fake.loading) == 2 and fake.calls == []
    assert 'model' not in progress and fake.model.training is True
    assert next(fake.model.parameters()).device.type == 'cpu'
class ListSubclass(list): pass
class SetSubclass(set): pass
class ForbiddenIterable:
    def __iter__(self): raise AssertionError('arbitrary iterable consumed')
    def __bool__(self): raise AssertionError('arbitrary truthiness consumed')
for key in keys:
    info = valid_info(); del info[key]; rejected(info)
    for value in (['unexpected diagnostic'], {'unexpected diagnostic'}):
        info = valid_info(); info[key] = value; rejected(info)
    for value in (None, (), frozenset(), {}, '', 0, iter(()), ListSubclass(), SetSubclass(), ForbiddenIterable()):
        info = valid_info(); info[key] = value; rejected(info)
# error_msgs remains an exact list, even when the key diagnostics use sets.
info = valid_info(); info['error_msgs'] = set(); rejected(info)
for info in (None, [], set()): rejected(info)
`);
});

test("wire orchestration preserves 2N identities, ordered scores, hashes and actual forward sizes", () => {
  synthetic(String.raw`
pairs = [pair(i, statement='' if i == 0 else 'é🙂') for i in range(3)]
report, scores, args, fake = job(pairs)
assert report['status'] == 'complete' and report['error'] is None, report
assert [(r['pairId'], r['arm']) for r in scores] == [(p['pairId'], a) for a in ('raw','context') for p in pairs]
assert all(set(r) == {'pairId','arm','score'} for r in scores)
assert [r['score'] for r in scores] == [1,1.25,2,3,3.25,4]
assert report['execution']['forwardCalls'] == 4 and report['execution']['batchSizes'] == [2,1,2,1]
assert report['execution']['peakAllocatedBytes'] == 1000 and report['execution']['peakReservedBytes'] == 2000
assert report['workerSha256'] == hashlib.sha256(worker_path.read_bytes()).hexdigest()
assert report['input'] == dict(sha256=args.input_sha256, bytes=len(Path(args.input).read_bytes()), pairs=3)
output = (Path(args.output_dir) / 'scores.jsonl').read_bytes()
assert report['output'] == dict(sha256=hashlib.sha256(output).hexdigest(), bytes=len(output), rows=6)
assert report['template'] == dict(version=m.TEMPLATE_VERSION, sha256=m.TEMPLATE_SHA256)
assert report['recipe'] == m.RECIPE
assert all(r['status'] == 'scored' and r['reason'] is None for r in report['tokenization'])
expected_keys = {'pairId','queryId','memoryId','revision','arm','status','reason','bodyStatus','bodyBytes','bodySha256',
    'queryTokensOriginal','bodyTokensOriginal','bodyTokensUsed','bodyWindowEndCodePoints','bodyWindowBytes',
    'bodyWindowSha256','bodyTruncated','queryTokens','documentTokens','pairTokens','paddingTokens',
    'queryMetadataTokens','documentMetadataTokens'}
assert all(set(r) == expected_keys for r in report['tokenization'])
assert all(all(r[k] is not None for k in expected_keys - {'reason'}) for r in report['tokenization'])
assert report['tokenization'][0]['bodyStatus'] == 'empty' and report['tokenization'][0]['bodyTokensOriginal'] == 0
assert report['tokenization'][1]['bodyBytes'] == 6 and report['tokenization'][1]['bodyWindowEndCodePoints'] == 2
assert all(r['paddingTokens'] + r['pairTokens'] == 1024 for r in report['tokenization'])
assert sorted(p.name for p in Path(args.output_dir).iterdir()) == ['report.json','scores.jsonl']
before = (Path(args.output_dir) / 'report.json').read_bytes()
try: m.run_job(args, deadline())
except FileExistsError: pass
else: raise AssertionError('existing output reused')
assert (Path(args.output_dir) / 'report.json').read_bytes() == before
`);
});

test("budget partial retains both-arm denominators; OOM stops without fallback or retry", () => {
  synthetic(String.raw`
class DenseQuery(Tokenizer):
    def tokens(self, text):
        if text == 'q'*193: return [200]*386
        return super().tokens(text)
report, scores, args, fake = job([pair(0, queryText='q'*193), pair(1)], native(DenseQuery()))
assert report['status'] == 'partial' and len(scores) == 2
assert [r['status'] for r in report['tokenization']] == ['rejected','scored','rejected','scored']
assert report['tokenization'][0]['queryTokensOriginal'] == 386
assert report['tokenization'][0]['paddingTokens'] is None
assert report['execution']['batchSizes'] == [1,1]
fake = native(mode='oom', fail_on=2)
report, scores, args, fake = job([pair(i) for i in range(5)], fake)
assert report['status'] == 'partial' and len(scores) == 2
assert report['execution']['forwardCalls'] == 2 and report['execution']['batchSizes'] == [2,2]
assert len(fake.calls) == 2 and len(fake.loading) == 2
assert [r['status'] for r in report['tokenization']] == ['scored','scored','failed','failed','not_run'] + ['not_run']*5
assert all(r['reason'] is not None for r in report['tokenization'][2:])
assert report['tokenization'][4]['paddingTokens'] is None
fake = native(mode='nan')
report, scores, args, fake = job([pair(0), pair(1)], fake)
assert report['status'] == 'failed' and report['error'] == 'NONFINITE_LOGIT'
assert scores == [] and report['output']['sha256'] == hashlib.sha256(b'').hexdigest()
assert report['execution']['forwardCalls'] == 1
`);
});

test("invalid wire/input binding produces failed report, unknown N and no model dispatch", () => {
  synthetic(String.raw`
cases = []
missing = pair(); del missing['statement']; cases.append(([missing], 'PAIR_FIELDS'))
extra = pair(); extra['gold'] = []; cases.append(([extra], 'PAIR_FIELDS'))
bad = pair(); bad['statement'] = None; cases.append(([bad], 'PAIR_TEXT_TYPE'))
bad = pair(); bad['pairId'] = '0'*64; cases.append(([bad], 'PAIR_ID_HASH'))
cases.append(([pair(),pair()], 'DUPLICATE_PAIR'))
cases.extend([([pair(0, queryText='🙂'*129)], 'PAIR_TEXT_LIMIT'),
              ([pair(0, statement='🙂'*2049)], 'PAIR_TEXT_LIMIT'),
              ([pair(0, queryId='a'*121)], 'PAIR_IDENTITY'),
              ([pair(0, memoryId='_bad')], 'PAIR_IDENTITY'),
              ([pair(0, kind='unknown')], 'PAIR_KIND'),
              ([pair(0, asOf='2026-01-02T00:00:00.000Z')], 'PAIR_DAY'),
              ([pair(0, createdAt='2026-01-02')], 'PAIR_CREATED_AT'),
              ([pair(0, validFrom='2026-12-31', validTo='2026-01-01')], 'PAIR_VALIDITY')])
for rows, error in cases:
    fake = native(); report, scores, args, _ = job(rows, fake)
    assert report['status'] == 'failed' and report['error'] == error
    assert report['input']['pairs'] is None and report['tokenization'] == []
    assert fake.calls == [] and fake.loading == [] and scores == []
fake = native(); report, scores, args, _ = job([pair()], fake, input_sha256='0'*64)
assert report['error'] == 'INPUT_SHA256_MISMATCH' and fake.loading == []
assert report['input']['sha256'] != '0'*64 and report['input']['pairs'] is None
oversized = test_root / 'oversized-line.jsonl'
payload = b' ' * (m.MAX_LINE_BYTES + 1)
oversized.write_bytes(payload)
measurement = dict(sha256=None, bytes=None, pairs=None)
expect('INPUT_LINE_LIMIT', lambda: m.read_pairs(oversized, hashlib.sha256(payload).hexdigest(), deadline(), measurement))
assert measurement['pairs'] is None
assert m.validate_pair(pair(0, queryText='🙂'*128, statement='🙂'*2048))['statement'] == '🙂'*2048
`);
});
