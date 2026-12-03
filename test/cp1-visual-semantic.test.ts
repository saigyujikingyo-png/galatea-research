import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EventEmitter } from 'node:events';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { syncBuiltinESMExports } from 'node:module';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { liveNetworkN2TensorLayout } from '../src/affect-live-network-n2.ts';
import { readNativePerceptualSituation } from '../src/perceptual-cycle.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';

const sourceBinding = { modelManifestSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64), promptSha256: 'c'.repeat(64) };
function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-semantic-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic actual CP1/Host with native n2 test weights; mocked counter and HTTP only. No device or model.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const shape = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, visualProfile: 'V12-frame-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, row) => n + row.length, 0));
  for (const row of layout) for (let i=0;i<row.length;i++) bytes.writeFloatLE(row.name.endsWith('.tauMs') ? 60000 : 0, 4*(row.offset+i));
  const weightsSha256 = createHash('sha256').update(bytes).digest('hex'), manifestPath = join(root, 'manifest.json'), weightsPath = join(root, 'weights.bin');
  writeFileSync(weightsPath, bytes); writeFileSync(manifestPath, JSON.stringify({ format: 'affect-live-n2', ...shape,
    measurementProfile: 'source-sample-v1', weightsSha256, e64Binding: null,
    sourceVersions: { native19:'native', B12:'b', D6:'d', E64:'disabled', V12:'edge-visual-features/1' } }));
  const semantic = { version: 'visual-semantic/1' as const, maxAgeMs: 5000, binding: { ...sourceBinding } };
  const config: Cp1LocalBindingsConfig = { ...base,
    vault: { ...base.vault, maxCalls: 120, callBudgetProfile: 'cp1-30m-120-v1', storageProfile: 'blocks-br4-safety-br4-v1' },
    limits: { total: 120, hourly: 120, daily: 120 },
    situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    perception: { journalId: base.perception.journalId, body: base.perception.body,
      eyes: { clock: 'synthetic-camera', motion_threshold: { value: .15, source: 'synthetic' } },
      visualScene: { version: 'visual-scene/1', maxAgeMs: 5000, detector: null }, visualSemantic: semantic },
    decision: { ...base.decision, affect: { mode: 'network-n2', manifestPath, weightsPath, weightsSha256, usePredictedModulation: false } } };
  const rows = () => readdirSync(runDirectory).filter(n => n.endsWith('.ndjson')).flatMap(n =>
    readFileSync(join(runDirectory, n), 'utf8').trim().split('\n').map(line => JSON.parse(line)));
  return { root, config, semantic, rows, base };
}
function services(t: TestContext) {
  const requests: Record<string, unknown>[] = [], workers: WorkerOptions[] = [];
  class Counter extends EventEmitter {
    control: Int32Array;
    constructor(options: WorkerOptions) { super(); workers.push(options); this.control = new Int32Array(options.workerData.control); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const mocked = t.mock.method(workerThreads, 'Worker', function(_file: string | URL, options?: WorkerOptions) {
    assert(options); return new Counter(options);
  }); syncBuiltinESMExports();
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async(_input, init) => {
    assert.ok(typeof init?.body === 'string'); requests.push(JSON.parse(init.body) as Record<string, unknown>);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant',
      content: JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SILENT' ? 4 : -4])), payloads: {} }) } }] }),
    { headers: { 'content-type': 'application/json' } });
  };
  t.after(() => { globalThis.fetch = oldFetch; mocked.mock.restore(); syncBuiltinESMExports(); });
  return { requests, workers };
}
function input(binding: ReturnType<typeof createCp1LocalBindings>) {
  const receive = (record: Record<string, unknown>, seq: number) => binding.perception.receive({
    body_id: 'synthetic-body', session: 'synthetic-session', seq, ...record });
  assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: binding.perception.probe().nonce,
    clocks: { 'synthetic-camera': 100 } }, 1).outcome, 'ADMITTED');
  assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open', frame_ready: true,
    action: null, nonce: null, why: null, t: 100, clock: 'synthetic-camera' }, 2).outcome, 'ADMITTED');
  const frame = { source: 'synthetic', sourceEpoch: 'epoch', sampleSeq: 1, t: 100, clock: 'synthetic-camera', width: 640, height: 480 };
  assert.equal(receive({ iface: 'visual-scene/1', kind: 'scene_snapshot', status: 'observed', why: null, t: 100, clock: 'synthetic-camera', frame,
    features: { sourceVersion:'edge-visual-features/1', sourceEpoch:'epoch', sampleSeq:1, values:[.8,0,0,0,0,0,0,0,0,0,0,0],
      known:[true,false,false,false,false,false,false,false,false,false,false,false] }, lightReference: null, objects: null }, 3).outcome, 'ADMITTED');
  return { receive, record: { iface: 'visual-semantic/1', kind: 'visual_semantic', frame, t: 100, clock: 'synthetic-camera',
    binding: sourceBinding, status: 'uncertain', description: 'A cup may be beside a book. OCR might read "hello".', why: null } };
}
test('actual CP1 semantic-only path loads native V12 and supplies the next original Host request without image services', async t => {
  const f = fixture(t), s = services(t), binding = createCp1LocalBindings(f.config, { send: () => { throw Error('UNEXPECTED_EFFECTOR'); } });
  try {
    f.semantic.maxAgeMs = 1; f.semantic.binding.promptSha256 = 'd'.repeat(64);
    const i = input(binding), result = i.receive(i.record, 4);
    assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, null); assert.equal(s.requests.length, 0);
    const snapshot = binding.perception.port.capture(); assert.equal(readNativePerceptualSituation(binding.perception.port, snapshot)?.semanticPresent, true);
    const out = await binding.host.considerCognitive({ requestId: 'synthetic-semantic-next', selection: binding.select() });
    assert.equal(out.kind, 'SELECTED'); assert.equal(s.requests.length, 1);
    const text = JSON.stringify(s.requests[0]);
    assert(text.includes('A cup may be beside a book.')); assert(text.includes('visual_semantics')); assert(text.includes('capture_age_ms'));
    assert(text.includes('this moment carries a model description of an earlier capture'));
    assert(!text.includes('nothing they see reaches you yet')); assert(!text.includes('image_url'));
    assert.equal(s.workers.length, 1); assert.equal(s.workers[0]?.workerData.imageTokenization, undefined);
    const start = f.rows().find(row => row.phase === 'START'); assert(start);
    assert.equal(start.visualSemantic.version, 'visual-semantic/1'); assert.equal(start.visualSemantic.maxAgeMs, 5000);
    assert.deepEqual(start.visualSemantic.binding, sourceBinding); assert.equal(start.affect.loaded, true);
    assert.equal(Object.hasOwn(start, 'visualGlance'), false); assert(!JSON.stringify(start).includes('cup may be'));
  } finally { await binding.close(); }
});
test('the actual unconfigured CP1 path keeps its old request and startup fields', async t => {
  const f = fixture(t), s = services(t); const { visualSemantic: _semantic, ...perception } = f.config.perception;
  const binding = createCp1LocalBindings({ ...f.config, perception }, { send: () => { throw Error('UNEXPECTED_EFFECTOR'); } });
  try {
    const i = input(binding); assert.equal(i.receive(i.record, 4).code, 'VISUAL_SEMANTIC_NOT_CONFIGURED');
    await binding.host.considerCognitive({ requestId: 'synthetic-no-semantic', selection: binding.select() });
    assert.equal(s.requests.length, 1); const text = JSON.stringify(s.requests[0]);
    assert(!text.includes('visual_semantics')); assert(text.includes('nothing they see reaches you yet'));
    assert.equal(Object.hasOwn(f.rows().find(row => row.phase === 'START'), 'visualSemantic'), false);
  } finally { await binding.close(); }
});
test('semantic opt-in requires scene, eyes and V2, and rejects getters before opening the original instance', t => {
  for (const mode of ['getter', 'v1', 'no-eyes', 'no-scene', 'bad-binding'] as const) {
    const f = fixture(t); let config = f.config, reads = 0;
    if (mode === 'getter') Object.defineProperty(config.perception, 'visualSemantic', { enumerable: true, get() { reads++; return f.semantic; } });
    if (mode === 'v1') { const { observationVersion: _v, ...rest } = config; config = rest; }
    if (mode === 'no-eyes') { const { eyes: _eyes, ...perception } = config.perception; config = { ...config, perception }; }
    if (mode === 'no-scene') { const { visualScene: _scene, ...perception } = config.perception; config = { ...config, perception }; }
    if (mode === 'bad-binding') f.semantic.binding.promptSha256 = 'unbound';
    assert.throws(() => createCp1LocalBindings(config, { send: () => 'not_sent' }), /VISUAL_(SCENE|SEMANTIC)/);
    assert.equal(reads, 0); assert.equal(existsSync(config.authority.directory), false);
  }
});
