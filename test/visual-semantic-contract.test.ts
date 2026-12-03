import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeEdgeRecord } from '../src/edge-percept-contract.ts';
import { captureVisualSemanticConfig, decodeVisualSemanticRecord, assertVisualSemanticBinding,
  VISUAL_SEMANTIC_REASONS } from '../src/visual-semantic-contract.ts';

const binding = { modelManifestSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64), promptSha256: 'c'.repeat(64) };
const record = () => ({ iface: 'visual-semantic/1', kind: 'visual_semantic', body_id: 'synthetic', session: 'session', seq: 1,
  frame: { source: 'synthetic', sourceEpoch: 'camera-epoch', sampleSeq: 7, t: 100, clock: 'camera-clock', width: 640, height: 480 },
  t: 102, clock: 'camera-clock', binding: { ...binding }, status: 'described', description: 'A cup may be beside a book. Text: "hello".', why: null });

test('single-frame semantic records enter the original closed decoder with bounded model estimates', () => {
  for (const status of ['described', 'uncertain']) {
    const input = { ...record(), status }, output = decodeEdgeRecord(input);
    assert.deepEqual(output, input); assert(Object.isFrozen(output));
    assert.equal(decodeVisualSemanticRecord(input).description, input.description);
  }
  for (const why of VISUAL_SEMANTIC_REASONS) {
    const input = { ...record(), status: 'unavailable', description: null, why };
    assert.deepEqual(decodeVisualSemanticRecord(input), input);
  }
});
test('semantic configuration is pure, copied, bounded and model-backend independent', () => {
  const input = { version: 'visual-semantic/1', maxAgeMs: 5000, binding: { ...binding } };
  const config = captureVisualSemanticConfig(input); input.binding.promptSha256 = 'd'.repeat(64); input.maxAgeMs = 1;
  assert.equal(config.maxAgeMs, 5000); assert.equal(config.binding.promptSha256, binding.promptSha256);
  assert(Object.isFrozen(config.binding)); assertVisualSemanticBinding(decodeVisualSemanticRecord(record()), config);
  assert.throws(() => assertVisualSemanticBinding(decodeVisualSemanticRecord({ ...record(), binding: input.binding }), config), /BINDING/);
  for (const maxAgeMs of [0, 5001, Infinity, NaN]) assert.throws(() => captureVisualSemanticConfig({ ...input, maxAgeMs }));
});
test('record status, source time, size, identity and free-form extra fields are checked', () => {
  const r = record();
  for (const patch of [
    { t: 99 }, { clock: 'other-clock' }, { frame: null }, { seq: -1 }, { frame: { ...r.frame, sampleSeq: .5 } },
    { status: 'current' }, { status: 'unavailable', why: 'timeout' }, { why: 'timeout' },
    { status: 'unavailable', description: null, why: 'free-form-error' },
    { description: '' }, { description: ' ' }, { description: '\ud800' }, { description: '\0' },
    { description: '字'.repeat(683) }, { description: 'x'.repeat(2049) },
    { binding: { ...binding, modelManifestSha256: 'NVFP4' } }, { caption: 'not part of this record' },
  ]) assert.throws(() => decodeVisualSemanticRecord({ ...r, ...patch }));
  assert.equal(decodeVisualSemanticRecord({ ...r, description: 'x'.repeat(2048) }).description?.length, 2048);
});
test('semantic decoding never invokes getters or accepts a window in place of an exact frame', () => {
  let reads = 0; const r = record();
  Object.defineProperty(r, 'description', { enumerable: true, get() { reads++; return 'injected'; } });
  assert.throws(() => decodeVisualSemanticRecord(r)); assert.equal(reads, 0);
  assert.throws(() => decodeVisualSemanticRecord({ ...record(), frames: [record().frame] }));
  const c = { version: 'visual-semantic/1', maxAgeMs: 5000, binding: { ...binding } };
  Object.defineProperty(c, 'binding', { enumerable: true, get() { reads++; return binding; } });
  assert.throws(() => captureVisualSemanticConfig(c)); assert.equal(reads, 0);
});
