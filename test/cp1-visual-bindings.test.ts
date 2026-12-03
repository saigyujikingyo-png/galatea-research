import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { liveNetworkN2TensorLayout } from '../src/affect-live-network-n2.ts';
import { readNativeVisualSituation } from '../src/perceptual-cycle.ts';
import { PERCEPTUAL_JOURNAL_FILE } from '../src/perceptual-journal.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';

// Actual CP1/Host/Store/perceptual assembly. Only the Raw answer and counter transport
// are synthetic; no official tokenization, camera, model or learned-quality claim.
function fixture(t: TestContext, visual = true, longSession = true) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-visual-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic CP1 visual assembly. Retain originals, no device or model.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const config: Cp1LocalBindingsConfig = { ...base, perception: { journalId: base.perception.journalId, body: base.perception.body },
    ...(visual ? {
      vault: longSession
        ? { ...base.vault, maxCalls: 120, callBudgetProfile: 'cp1-30m-120-v1', storageProfile: 'blocks-br4-safety-br4-v1' }
        : { ...base.vault, maxCalls: 32 },
      limits: longSession ? { total: 120, hourly: 120, daily: 120 } : { total: 32, hourly: 32, daily: 32 },
      perception: { journalId: base.perception.journalId, body: base.perception.body,
        eyes: { clock: 'synthetic-camera', motion_threshold: { value: .15, source: 'synthetic-calibration' } },
        visualGlance: { version: 'visual-glance/2', reflex: 'ORIENT_AND_SEE' } },
      situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
      http: { ...base.http, imageInputProfile: 'nemotron-look-pair-v2' },
      tokenizer: { ...base.tokenizer, imageTokenization: { endpoint: 'https://synthetic.invalid/tokenize',
        model: base.http.model, maxModelLen: 16384, timeoutMs: 1000 } },
    } : {}) };
  const rows = () => readdirSync(runDirectory).filter(name => name.endsWith('.ndjson'))
    .flatMap(name => readFileSync(join(runDirectory, name), 'utf8').trim().split('\n').map(line => JSON.parse(line)));
  return { root, runDirectory, config, rows };
}
function offline(t: TestContext) {
  let fetches = 0;
  const old = globalThis.fetch; globalThis.fetch = (() => { fetches++; throw new Error('NO_NETWORK'); }) as typeof fetch;
  const workers = t.mock.method(workerThreads, 'Worker', function () { throw new Error('NO_WORKER'); }); syncBuiltinESMExports();
  t.after(() => { globalThis.fetch = old; workers.mock.restore(); syncBuiltinESMExports(); });
  return { fetches: () => fetches, workers: () => workers.mock.callCount() };
}
function input(bindings: ReturnType<typeof createCp1LocalBindings>) {
  let seq = 0;
  const common = () => ({ body_id: 'synthetic-body', session: 'synthetic-session', seq: ++seq });
  const echo = bindings.perception.probe();
  assert.equal(bindings.perception.receive({ ...common(), iface: 'edge-perception/0.3', kind: 'link_echo',
    nonce: echo.nonce, clocks: { 'synthetic-camera': 100 } }).outcome, 'ADMITTED');
  assert.equal(bindings.perception.receive({ ...common(), iface: 'edge-perception/0.4', kind: 'sensory_status',
    sense: 'camera', state: 'open', frame_ready: true, action: null, nonce: null, why: null, t: 100, clock: 'synthetic-camera' }).outcome, 'ADMITTED');
  return common;
}
function jpeg(width: number, height: number): string {
  const bytes = [255,216,255,226,0,2,255,192,0,11,8,height>>8,height&255,width>>8,width&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217];
  return 'data:image/jpeg;base64,' + Buffer.from(bytes).toString('base64');
}
function untrainedVisual(root: string) {
  const shape = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, visualProfile: 'V12-frame-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, r) => n + r.length, 0));
  for (const r of layout) for (let i = 0; i < r.length; i++) bytes.writeFloatLE(r.name.endsWith('.tauMs') ? 60000 :
    r.name === 'groups.V12.weight' && i === 0 ? 1 : r.name === 'layers.0.weight_ih' && i >= 4 ? 1 : 0, 4 * (r.offset + i));
  const weightsSha256 = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-live-n2', ...shape, weightsSha256, measurementProfile: 'source-sample-v1', e64Binding: null,
    sourceVersions: { native19: 'core-native19/1', B12: 'disabled-B12', D6: 'disabled-D6', E64: 'disabled-E64', V12: 'edge-visual-features/1' } };
  const manifestPath = join(root, 'synthetic-n2.json'), weightsPath = join(root, 'synthetic-n2.f32');
  writeFileSync(manifestPath, JSON.stringify(manifest)); writeFileSync(weightsPath, bytes);
  return { mode: 'network-n2' as const, manifestPath, weightsPath, weightsSha256, usePredictedModulation: false as const };
}

test('default actual CP1 adds no visual metadata, owner or worker and retains text bounds', async t => {
  const f = fixture(t, false), unused = offline(t); let sends = 0;
  const bindings = createCp1LocalBindings(f.config, { send: () => { sends++; return 'not_sent'; } });
  try { assert.equal(readNativeVisualSituation(bindings.perception.port, bindings.perception.port.capture()), null); }
  finally { await bindings.close(); }
  assert.equal(unused.fetches(), 0); assert.equal(unused.workers(), 0); assert.equal(sends, 0);
  const [start, close] = f.rows(); assert.deepEqual(f.rows().map(row => row.phase), ['START', 'CLOSE']);
  assert.equal(Object.hasOwn(start, 'visualGlance'), false); assert.equal(Object.hasOwn(start.tokenizer, 'mode'), false);
  assert.equal(start.vaultReserved, 0); assert.equal(start.limits.vaultLifetimeCalls, 32); assert.equal(close.closeError, false);
  assert(start.limits.maxMessageBytes < 32768);
});

test('explicit visual config is captured before construction and retained for actual reflex sends', async t => {
  const f = fixture(t), unused = offline(t), sent: EffectorCommand[] = [];
  const bindings = createCp1LocalBindings(f.config, { send: c => { sent.push(c); return 'handed_over'; } });
  try {
    (f.config.perception.visualGlance as { reflex: string }).reflex = 'REPORT_ONLY';
    const common = input(bindings);
    assert.equal(bindings.perception.receive({ ...common(), iface: 'visual-glance/2', kind: 'visual_attention',
      frame: { source: 'synthetic', sourceEpoch: 'synthetic-capture', sampleSeq: 1, t: 100, clock: 'synthetic-camera', width: 640, height: 480 },
      cause: 'motion', strength: .8, point: { x: .8, y: .25 }, selfCaused: false, cameraMotion: false }).outcome, 'ADMITTED');
    assert.equal(sent.length, 1); assert.equal(sent[0]!.kind, 'look');
    const command = sent[0] as VisualCommand;
    assert.equal(bindings.perception.receive({ ...common(), iface: 'visual-glance/2', kind: 'look_result', action: command.action,
      nonce: command.nonce, status: 'unavailable', why: 'frame_unavailable', t: 100, clock: 'synthetic-camera', gaze: command.gaze,
      frame: null, crop: null, features: null, lightReference: null, images: null }).outcome, 'ADMITTED');
  } finally { await bindings.close(); }
  const start = f.rows()[0]; assert.equal(start.visualGlance.reflex, 'ORIENT_AND_SEE');
  assert.equal(start.visualGlance.version, 'visual-glance/2'); assert.equal(start.visualGlance.imageInputProfile, 'nemotron-look-pair-v2');
  assert.deepEqual(Object.keys(start.visualGlance.tokenization).sort(), ['bindingSha256', 'maxModelLen', 'sameService', 'thinking']);
  assert.equal(start.visualGlance.tokenization.maxModelLen, 16384); assert.equal(start.visualGlance.tokenization.thinking, 'off');
  assert.equal(start.visualGlance.tokenization.sameService, true); assert.match(start.visualGlance.tokenization.bindingSha256, /^[0-9a-f]{64}$/);
  assert.equal(JSON.stringify(f.rows()).includes('MUST_NOT_READ'), false); assert.equal(JSON.stringify(f.rows()).includes('/tokenize'), false);
  assert.equal(unused.fetches(), 0); assert.equal(unused.workers(), 0);
});

test('partial visual prerequisites fail before original instance creation instead of enabling other switches', t => {
  const unused = offline(t);
  const cases: Array<(c: any) => void> = [c => delete c.perception.eyes, c => delete c.observationVersion,
    c => delete c.situated,
    c => delete c.http.imageInputProfile, c => delete c.tokenizer.imageTokenization];
  for (const change of cases) {
    const f = fixture(t); change(f.config);
    assert.throws(() => createCp1LocalBindings(f.config, { send: () => { throw new Error('NO_SEND'); } }),
      /CP1_VISUAL_|WF1_FIELDS/);
    assert.deepEqual(readdirSync(f.runDirectory), []); assert.equal(existsSync(f.config.authority.directory), false);
  }
  const f = fixture(t); let accessed = 0;
  Object.defineProperty(f.config.perception, 'visualGlance', { enumerable: true, get() { accessed++; throw new Error('GETTER'); } });
  assert.throws(() => createCp1LocalBindings(f.config, { send: () => 'not_sent' }), /CP1_VISUAL_CONFIG/); assert.equal(accessed, 0);
  assert.equal(unused.fetches(), 0); assert.equal(unused.workers(), 0);
});

test('same-service image binding refuses wrong origin, model, size and invalid options before a child or vault', t => {
  const unused = offline(t);
  const cases: Array<(c: any) => void> = [c => { c.tokenizer.imageTokenization.endpoint = 'https://different.invalid/tokenize'; },
    c => { c.tokenizer.imageTokenization.model = 'different'; }, c => { c.tokenizer.imageTokenization.maxModelLen = 8192; },
    c => { c.tokenizer.imageTokenization.timeoutMs = 15001; }, c => { c.http.endpoint = 'https://synthetic.invalid/custom'; }];
  for (const change of cases) {
    const f = fixture(t); change(f.config);
    assert.throws(() => createCp1LocalBindings(f.config, { send: () => 'not_sent' }), /CP1_VISUAL_TOKENIZER_BINDING|TOKENIZER_CONFIG/);
    assert.deepEqual(readdirSync(f.runDirectory), []); assert.equal(existsSync(f.config.authority.directory), false);
  }
  const f = fixture(t, false);
  (f.config.tokenizer as { imageTokenization?: unknown }).imageTokenization = { endpoint: 'https://synthetic.invalid/tokenize' };
  assert.throws(() => createCp1LocalBindings(f.config, { send: () => 'not_sent' }), /CP1_VISUAL_CONFIG/);
  assert.equal(unused.fetches(), 0); assert.equal(unused.workers(), 0);
});

test('a genuinely loaded V12 artifact requires explicit vision while missing weights retain original neutral fallback', async t => {
  const unused = offline(t), f = fixture(t, false), affect = untrainedVisual(f.root);
  const config = { ...f.config, decision: { ...f.config.decision, affect } };
  assert.throws(() => createCp1LocalBindings(config, { send: () => 'not_sent' }), /CP1_VISUAL_AFFECT_BINDING/);
  assert.deepEqual(readdirSync(f.runDirectory), []);
  writeFileSync(affect.weightsPath, Buffer.from([1]));
  const bindings = createCp1LocalBindings(config, { send: () => 'not_sent' }); await bindings.close();
  assert.equal(f.rows()[0].affect.loaded, false); assert.equal(Object.hasOwn(f.rows()[0], 'visualGlance'), false);
  assert.equal(unused.fetches(), 0); assert.equal(unused.workers(), 0);
});

for (const longSession of [false, true]) test(`actual CP1 Host LOOK uses original ${longSession ? 120 : 32}-call budget and consumes each pair once`, async t => {
  const f = fixture(t, true, longSession), sent: EffectorCommand[] = [], counted: Array<{ image: boolean; messages: unknown }> = [], workers: any[] = [];
  // Preserve the real counter function/WeakMap identity; replace only its transport.
  class SyntheticCounterWorker extends EventEmitter {
    control: Int32Array; image: boolean;
    constructor(filename: string | URL, options?: WorkerOptions) { super(); const data = options!.workerData;
      this.control = new Int32Array(data.control); this.image = String(filename).endsWith('image-token-counter.mjs');
      workers.push({ image: this.image, data }); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number; encoded?: string }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); counted.push({ image: this.image, messages: JSON.parse(message.encoded!) });
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  // Return the synthetic instance explicitly: node:test keeps the original constructor
  // as newTarget, so passing this unrelated class directly would retain Worker.prototype.
  const counter = t.mock.method(workerThreads, 'Worker', function (filename: string | URL, options?: WorkerOptions) {
    return new SyntheticCounterWorker(filename, options);
  }); syncBuiltinESMExports();
  const previousFetch = globalThis.fetch, requests: any[] = [];
  globalThis.fetch = async (_url, init) => { requests.push(JSON.parse(init!.body as string));
    const look = requests.length === 1, final = { version: 5,
      z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === (look ? 'ACT' : 'SILENT') ? 2 : -2])),
      payloads: look ? { ACT: { action: 'LOOK' } } : {} };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(final) } }] }),
      { headers: { 'content-type': 'application/json' } }); };
  t.after(() => { globalThis.fetch = previousFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  const config = { ...f.config, decision: { ...f.config.decision, affect: untrainedVisual(f.root) } };
  const bindings = createCp1LocalBindings(config, { send: command => { sent.push(command); return 'handed_over'; } });
  t.after(async () => { await bindings.close(); });
  const common = input(bindings);
  async function call(id: string) {
    const result = await bindings.host.considerCognitive({ requestId: id, selection: bindings.select() });
    for (let n = 0; n < 100 && bindings.host.snapshot().actualPending; n++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(bindings.host.snapshot().actualPending, false); assert.equal(result.kind, 'SELECTED', JSON.stringify(result)); return result;
  }
  const first = await call('synthetic-look'); assert.equal('option' in first && first.option, 'ACT');
  assert.equal(sent.length, 1); assert.equal(sent[0]!.kind, 'look');
  const command = sent[0] as VisualCommand, gaze = command.gaze, crop = visualCrop(640, 480, gaze);
  const coarse = jpeg(384, 216), detail = jpeg(448, 448);
  assert.equal(bindings.perception.receive({ ...common(), iface: 'visual-glance/2', kind: 'look_result', action: command.action,
    nonce: command.nonce, status: 'seen', why: null, t: 100, clock: 'synthetic-camera', gaze,
    frame: { source: 'synthetic', sourceEpoch: 'synthetic-capture', sampleSeq: 1, t: 100, clock: 'synthetic-camera', width: 640, height: 480 }, crop,
    features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'synthetic-capture', sampleSeq: 1,
      values: [.8,0,.2,0,.5,.3,.1,-.5,.5,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
      known: [true,false,true,false,true,true,true,true,true,true,true,true] }, lightReference: null,
    images: [{ type: 'image_url', image_url: { url: coarse } }, { type: 'image_url', image_url: { url: detail } }] }).outcome, 'ADMITTED');
  assert.equal(bindings.perception.port.capture().text.includes('base64'), false);
  (config.tokenizer.imageTokenization as { model: string }).model = 'mutated-after-binding';
  const second = await call('synthetic-seen'); assert.equal('option' in second && second.option, 'SILENT');
  await call('synthetic-no-second-image'); assert.equal(requests.length, 3);
  const hasImages = (request: any) => request.messages.some((m: any) => Array.isArray(m.content));
  assert.deepEqual(requests.map(hasImages), [false, true, false]);
  const imageMessage = requests[1].messages.find((m: any) => Array.isArray(m.content));
  assert.deepEqual(imageMessage.content.filter((p: any) => p.type === 'image_url').map((p: any) => p.image_url.url), [coarse, detail]);
  assert(counted.some(c => c.image && JSON.stringify(c.messages) === JSON.stringify(requests[1].messages)));
  assert.equal(workers.filter(w => w.image).length, 1); assert.equal(workers.find(w => w.image).data.config.tokenization.model, f.config.http.model);
  assert.equal(Object.hasOwn(workers.find(w => !w.image).data.config, 'imageTokenization'), false);
  await bindings.close(); const start = f.rows()[0];
  assert.equal(start.affect.loaded, true); assert.equal(start.vaultReserved, 0);
  assert.equal(start.limits.vaultConfiguredCalls, longSession ? 120 : 32);
  assert.equal(start.limits.vaultLifetimeCalls, longSession ? 120 : 32);
  assert.equal(start.tokenizer.mode, 'PERSISTENT_EXACT_V1');
  assert.equal(Object.hasOwn(start, 'callBudgetProfile'), longSession);
  const reopened = createCp1LocalBindings({ ...config, mode: 'open', run: start.run,
    authority: { ...config.authority, mode: 'open' }, tokenizer: { ...config.tokenizer,
      imageTokenization: { ...config.tokenizer.imageTokenization!, model: config.http.model } } },
    { send: () => { throw new Error('NO_REOPEN_SEND'); } });
  try {
    const resumed = f.rows().find(row => row.phase === 'START' && row.mode === 'open');
    assert.equal(resumed.vaultReserved, 3);
    assert.equal(resumed.limits.vaultConfiguredCalls, longSession ? 120 : 32);
    assert.equal(resumed.limits.counterDistinctCounts, start.limits.counterDistinctCounts);
    assert.equal(resumed.tokenizer.mode, 'PERSISTENT_EXACT_V1');
    assert.equal(requests.length, 3); assert.equal(workers.length, 2);
  } finally { await reopened.close(); }
  const logs = JSON.stringify(f.rows()); assert.equal(logs.includes('data:image/'), false); assert.equal(logs.includes(coarse), false);
  const journal = readFileSync(join(f.runDirectory, 'journal', PERCEPTUAL_JOURNAL_FILE)); assert.equal(journal.includes(Buffer.from(coarse)), false);
});
