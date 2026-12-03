import assert from 'node:assert/strict';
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
import { COGNITIVE_DECISION_V5 } from '../src/cognitive-effector-decision.ts';
import { COGNITIVE_DECISION_V6 } from '../src/cognitive-compact-decision.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';

function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-compact-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory); writeFileSync(join(root, 'INDEX.md'), 'Synthetic native CP1; no network or real tokenizer.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  // This original finite profile uses the real persistent Worker transport mocked below.
  const config: Cp1LocalBindingsConfig = { ...base,
    vault: { ...base.vault, maxCalls: 120, callBudgetProfile: 'cp1-30m-120-v1', storageProfile: 'blocks-br4-safety-br4-v1' },
    limits: { total: 120, hourly: 120, daily: 120 },
    perception: { journalId: base.perception.journalId, body: base.perception.body } };
  const rows = () => readdirSync(runDirectory).filter(name => name.endsWith('.ndjson'))
    .flatMap(name => readFileSync(join(runDirectory, name), 'utf8').trim().split('\n').map(line => JSON.parse(line)));
  return { root, config, rows };
}

for (const stable of [false, true]) for (const compact of [false, true]) test(`CP1 sends and records its actual ${compact ? 'V6' : 'default V5'} wire with ${stable ? 'stable' : 'default'} layout`, async t => {
  const f = fixture(t), counted: unknown[] = [], requests: any[] = [];
  class Counter extends EventEmitter {
    control: Int32Array;
    constructor(options: WorkerOptions) { super(); this.control = new Int32Array(options.workerData.control); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number; encoded?: string }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); counted.push(JSON.parse(message.encoded!));
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const worker = t.mock.method(workerThreads, 'Worker', function (_file: string | URL, options: WorkerOptions) { return new Counter(options); });
  syncBuiltinESMExports();
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async (_input, init) => {
    requests.push(JSON.parse(String(init!.body)));
    const scores = DECISION_OPTIONS.map(option => option === 'SILENT' ? 4 : -4);
    const final = { version: compact ? 6 : 5,
      z: compact ? scores : Object.fromEntries(DECISION_OPTIONS.map((option, i) => [option, scores[i]])), payloads: {} };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: JSON.stringify(final) } }] }), { headers: { 'content-type': 'application/json' } });
  };
  t.after(() => { globalThis.fetch = oldFetch; worker.mock.restore(); syncBuiltinESMExports(); });
  const config: Cp1LocalBindingsConfig = { ...f.config, ...(compact ? { decisionWire: 'compact-v6' as const } : {}),
    ...(stable ? { promptLayout: 'stable-prefix', situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: ['Synthetic standing declaration.'] } } : {}) };
  let sends = 0;
  const binding = createCp1LocalBindings(config, { send: () => { sends++; return 'not_sent'; } });
  try {
    // A later mutation cannot alter the already captured wire or START.
    Object.assign(config, { decisionWire: compact ? 'bad-later-value' : 'compact-v6' });
    Object.assign(config, { promptLayout: stable ? 'bad-later-value' : 'stable-prefix' });
    const echo = binding.perception.probe();
    assert.equal(binding.perception.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: 'synthetic-body',
      session: 'synthetic-session', seq: 1, nonce: echo.nonce, clocks: { 'synthetic-monotonic': 100 } }).outcome, 'ADMITTED');
    const result = await binding.host.considerCognitive({ requestId: 'one-compact-request', selection: binding.select() });
    for (let i = 0; i < 100 && binding.host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(result.kind, 'SELECTED', JSON.stringify(result)); assert.equal('option' in result && result.option, 'SILENT');
    assert.equal(requests.length, 1); assert.equal(sends, 0);
    const actual = requests[0];
    assert.equal(actual.response_format.json_schema.name, compact ? 'galatea_cognitive_decision_v6' : 'galatea_cognitive_decision_v5');
    assert.equal(actual.response_format.json_schema.schema.properties.version.const, compact ? 6 : 5);
    assert.equal(actual.messages[0].content, compact ? COGNITIVE_DECISION_V6 : COGNITIVE_DECISION_V5);
    assert(counted.some(messages => JSON.stringify(messages) === JSON.stringify(actual.messages)));
    assert(Buffer.byteLength(JSON.stringify(actual)) <= config.http.maxRequestBytes!);
    const start = f.rows().find(row => row.phase === 'START');
    assert.equal(start.versions.decisionProtocol, compact ? 'V6' : 'V5');
    assert.equal(Object.hasOwn(start, 'decisionWire'), compact);
    if (compact) assert.equal(start.decisionWire, 'compact-v6');
    assert.equal(Object.hasOwn(start, 'promptLayout'), stable);
    if (stable) {
      assert.equal(start.promptLayout, 'stable-prefix'); assert.equal(actual.messages[2].role, 'user');
      assert.equal(JSON.parse(actual.messages[2].content).purpose, 'bounded-cognitive-cycle-context');
      assert.match(JSON.parse(actual.messages[2].content).identity.english, /Synthetic standing declaration\./);
      assert.equal(actual.messages.at(-1).role, 'system'); assert.match(actual.messages.at(-1).content, /Right now:/);
    } else assert.equal(JSON.parse(actual.messages.at(-1).content).purpose, 'bounded-cognitive-cycle-context');
  } finally { await binding.close(); }
});

test('CP1 invalid or accessor layouts are rejected before original instance creation', t => {
  for (const accessor of [false, true]) {
    const f = fixture(t); let reads = 0;
    Object.defineProperty(f.config, 'promptLayout', accessor ? { enumerable: true, get() { reads++; return 'stable-prefix'; } }
      : { enumerable: true, value: 'other' });
    assert.throws(() => createCp1LocalBindings(f.config, { send: () => 'not_sent' }), /CP1_PROMPT_LAYOUT/);
    assert.equal(reads, 0); assert.equal(existsSync(f.config.authority.directory), false);
    assert.deepEqual(readdirSync(f.config.runDirectory), []);
  }
});

test('stable CP1 counts and sends one captured image pair; a late input waits for the next capture', async t => {
  const f = fixture(t), counted: Array<{ image: boolean; messages: readonly RawTextMessage[] }> = [];
  const requests: Array<{ messages: readonly RawTextMessage[] }> = [], sent: EffectorCommand[] = [];
  let duringCount: (() => void) | undefined;
  class Counter extends EventEmitter {
    control: Int32Array; image: boolean;
    constructor(file: string | URL, options: WorkerOptions) { super(); this.control = new Int32Array(options.workerData.control);
      this.image = String(file).endsWith('image-token-counter.mjs'); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number; encoded?: string }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); counted.push({ image: this.image, messages: JSON.parse(message.encoded!) });
      const callback = duringCount; duringCount = undefined; callback?.();
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const worker = t.mock.method(workerThreads, 'Worker', function (file: string | URL, options: WorkerOptions) { return new Counter(file, options); });
  syncBuiltinESMExports(); const originalFetch = globalThis.fetch;
  globalThis.fetch = async (_input, init) => {
    const body = init?.body; assert.ok(typeof body === 'string'); requests.push(JSON.parse(body));
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant',
      content: JSON.stringify({ version: 6, z: DECISION_OPTIONS.map(option => option === 'SILENT' ? 4 : -4), payloads: {} }) } }] }),
    { headers: { 'content-type': 'application/json' } });
  };
  t.after(() => { globalThis.fetch = originalFetch; worker.mock.restore(); syncBuiltinESMExports(); });
  const config: Cp1LocalBindingsConfig = { ...f.config, decisionWire: 'compact-v6', promptLayout: 'stable-prefix',
    situated: { version: 'situated-v1', channels: { voice: true, text: true }, declared: ['One synthetic declaration.'] },
    perception: { ...f.config.perception, eyes: { clock: 'camera', motion_threshold: { value: .1, source: 'synthetic' } },
      visualGlance: { version: 'visual-glance/2', reflex: 'REPORT_ONLY' } },
    http: { ...f.config.http, imageInputProfile: 'nemotron-look-pair-v2' },
    tokenizer: { ...f.config.tokenizer, imageTokenization: { endpoint: 'https://synthetic.invalid/tokenize',
      model: f.config.http.model, maxModelLen: 16384, timeoutMs: 1000 } } };
  const binding = createCp1LocalBindings(config, { send: command => { sent.push(command); return 'handed_over'; } });
  try {
    let seq = 0; const common = () => ({ body_id: 'synthetic-body', session: 'synthetic-session', seq: ++seq });
    assert.equal(binding.perception.receive({ ...common(), iface: 'edge-perception/0.3', kind: 'link_echo',
      nonce: binding.perception.probe().nonce, clocks: { camera: 100 } }).outcome, 'ADMITTED');
    assert.equal(binding.perception.receive({ ...common(), iface: 'edge-perception/0.4', kind: 'sensory_status',
      sense: 'camera', state: 'open', frame_ready: true, action: null, nonce: null, why: null, t: 100, clock: 'camera' }).outcome, 'ADMITTED');
    const dispatch = binding.perception.port.commit({ requestId: 'prior-stable-look', snapshot: binding.perception.port.capture(),
      action: { kind: 'visual', action: { action: 'LOOK' } }, selectedOption: 'ACT', validateBeforeSend: () => true });
    assert.equal(dispatch.commands[0]?.kind, 'LOOK');
    const command = sent[0] as VisualCommand, crop = visualCrop(640, 480, command.gaze);
    const jpeg = (w: number, h: number) => 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
      255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
    assert.equal(binding.perception.receive({ ...common(), iface: 'visual-glance/2', kind: 'look_result', action: command.action,
      nonce: command.nonce, status: 'seen', why: null, t: 100, clock: 'camera', gaze: command.gaze,
      frame: { source: 'synthetic', sourceEpoch: 'stable-frame', sampleSeq: 1, t: 100, clock: 'camera', width: 640, height: 480 }, crop,
      features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'stable-frame', sampleSeq: 1,
        values: [.8,0,.2,0,.5,.3,.1,-.5,.5,0,0,crop.width*crop.height/(640*480)], known: [true,false,true,false,true,true,true,true,true,true,true,true] },
      lightReference: null, images: [{ type: 'image_url', image_url: { url: jpeg(384,216) } },
        { type: 'image_url', image_url: { url: jpeg(448,448) } }] }).outcome, 'ADMITTED');
    duringCount = () => assert.equal(binding.perception.receive({ ...common(), iface: 'edge-perception/0.3', kind: 'text_arrival',
      device: 'chat', item: 'late-stable-item', sender_label: 'Synthetic', t_arrival: 100, clock: 'camera', size: 'short' }).outcome, 'ADMITTED');
    for (const requestId of ['stable-image-once', 'stable-next-capture']) {
      const result = await binding.host.considerCognitive({ requestId, selection: binding.select() });
      for (let i = 0; i < 100 && binding.host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
      assert.equal(binding.host.snapshot().actualPending, false); assert.equal(result.kind, 'SELECTED', JSON.stringify(result));
    }
    assert.equal(requests.length, 2); assert.equal(sent.length, 1);
    assert.deepEqual(requests.map(r => r.messages.some(m => typeof m.content !== 'string')), [true, false]);
    assert.deepEqual(requests[0]!.messages.slice(0, 3), requests[1]!.messages.slice(0, 3));
    const firstPerception = requests[0]!.messages[3]!.content, nextPerception = requests[1]!.messages[3]!.content;
    assert.ok(typeof firstPerception === 'string' && typeof nextPerception === 'string');
    assert.equal(Object.hasOwn(JSON.parse(firstPerception).now, 'unread'), false);
    const unread = JSON.parse(nextPerception).now.unread;
    assert.equal(unread.length, 1); assert.equal(unread[0].device, 'chat');
    assert.equal(unread[0].from, 'Synthetic'); assert.equal(unread[0].progress, 'unread');
    assert.ok(typeof unread[0].item === 'string' && unread[0].item.length > 0);
    assert.notEqual(unread[0].item, 'late-stable-item', 'original renderer exposes an opaque handle, not the wire item');
    const firstTail = requests[0]!.messages.at(-1)!, nextTail = requests[1]!.messages.at(-1)!;
    assert.equal(firstTail.role, 'system'); assert.ok(typeof firstTail.content === 'string');
    assert.match(firstTail.content, /this moment carries one panorama/);
    assert.ok(typeof nextTail.content === 'string'); assert.match(nextTail.content, /this moment contains no picture/);
    for (const request of requests) assert(counted.some(c => JSON.stringify(c.messages) === JSON.stringify(request.messages)));
    assert.equal(counted.filter(c => c.image).length, 1);
  } finally { await binding.close(); }
});

test('CP1 invalid or accessor compact flags are rejected before opening the native instance', t => {
  for (const accessor of [false, true]) {
    const f = fixture(t); let reads = 0;
    Object.defineProperty(f.config, 'decisionWire', accessor
      ? { enumerable: true, get() { reads++; return 'compact-v6'; } }
      : { enumerable: true, value: 'other' });
    assert.throws(() => createCp1LocalBindings(f.config, { send: () => 'not_sent' }), /CP1_DECISION_WIRE/);
    assert.equal(reads, 0); assert.equal(existsSync(f.config.authority.directory), false);
    assert.deepEqual(readdirSync(f.config.runDirectory), []);
  }
});
