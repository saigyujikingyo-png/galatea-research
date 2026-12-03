import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, createPerceptualCycle, readNativePerceptualSituation,
  readPerceptualDialogue, readPerceptualMemoryInput, takeNativeVisualInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot } from '../src/perceptual-cycle-port.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand, VisualFrame } from '../src/visual-glance-contract.ts';
import type { VisualNeuralSample } from '../src/visual-neural-input.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

// Independent longitudinal acceptance: real Core journal/Host, synthetic records and manual time.
// No camera, semantic model, tokenizer subprocess or external transport is used.
const BODY = 'synthetic-body', CAMERA = 'synthetic-camera';
const binding = { modelManifestSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64), promptSha256: 'c'.repeat(64) };
const sceneConfig = { version: 'visual-scene/1' as const, maxAgeMs: 5000, detector: null };
const semanticConfig = { version: 'visual-semantic/1' as const, maxAgeMs: 5000, binding };
type SemanticView = {
  status: 'current' | 'stale' | 'unknown' | 'unavailable'; why: string | null; capture_age_ms: number | null;
  result_status: 'described' | 'uncertain' | 'unavailable' | null; description: string | null;
  sceneRelation: 'same_capture' | 'earlier_capture' | 'unknown'; meaning: string;
};
type View = {
  now: { visual_semantics?: SemanticView; visual_scene?: { image_age_ms: number | null } };
  visual?: { lastObservation: { imageAgeMs: number | null } | null };
};
const parsed = (snapshot: NativePerceptualSnapshot) => JSON.parse(snapshot.text) as View;
function semanticView(snapshot: NativePerceptualSnapshot): SemanticView {
  const value = parsed(snapshot).now.visual_semantics;
  assert(value, 'opted-in snapshots must carry the semantic state');
  return value;
}
function ageNear(value: number | null, expected: number) {
  assert(value !== null && Math.abs(value - expected) < .01, 'expected original capture age ' + expected + ', got ' + value);
}
function features(frame: VisualFrame): VisualNeuralSample {
  return { sourceVersion: 'edge-visual-features/1', sourceEpoch: frame.sourceEpoch, sampleSeq: frame.sampleSeq,
    values: [.8, 0, .2, 0, .5, .3, .1, -.5, .5, 0, 0, 0],
    known: [true, false, true, false, true, true, true, true, true, false, false, false] };
}
function jpeg(width = 384, height = 216) {
  return 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,height>>8,height&255,width>>8,width&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
}
function seen(command: VisualCommand, frame: VisualFrame, completion: number) {
  const gaze = command.gaze, crop = visualCrop(frame.width, frame.height, gaze), measured = features(frame);
  return { iface: 'visual-glance/2', kind: 'look_result', action: command.action, nonce: command.nonce,
    status: 'seen', why: null, t: completion, clock: frame.clock, frame, gaze, crop, lightReference: null,
    features: { ...measured, values: [...measured.values.slice(0, 9), 2*gaze.x-1, 2*gaze.y-1, crop.width*crop.height/(frame.width*frame.height)],
      known: [...measured.known.slice(0, 9), true, true, true] },
    images: [{ type: 'image_url', image_url: { url: jpeg() } }, { type: 'image_url', image_url: { url: jpeg(448, 448) } }] };
}
function scene(frame: VisualFrame, completion = frame.t, measured: VisualNeuralSample | null = null) {
  return { iface: 'visual-scene/1', kind: 'scene_snapshot', status: 'observed', why: null,
    t: completion, clock: frame.clock, frame, features: measured, lightReference: null, objects: null };
}
function semantic(frame: VisualFrame, completion: number, description = 'Synthetic cup beside a synthetic book.',
  status: 'described' | 'uncertain' = 'described') {
  return { iface: 'visual-semantic/1', kind: 'visual_semantic', frame, t: completion, clock: frame.clock,
    binding, status, description, why: null };
}
function fixture(t: TestContext, flags: { enabled?: boolean; glance?: boolean; anchored?: boolean } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'semantic-boundary-')), clock = createManualLiveChoiceClock(100);
  writeFileSync(join(directory, 'INDEX.md'), 'Synthetic semantic boundary fixture; retained original journal, no model/device.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = {
    instanceDirectory: directory, journalId: 'semantic-boundary', body: { body_id: BODY, label: 'Synthetic' },
    clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2', affectNetwork: 'n2',
    eyes: { clock: CAMERA, motion_threshold: { value: .15, source: 'synthetic' } }, visualScene: sceneConfig,
    ...(flags.enabled === false ? {} : { visualSemantic: semanticConfig }),
    ...(flags.glance ? { visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } } : {}),
    send(command) { sent.push(command); return 'handed_over'; },
  };
  let cycle = createPerceptualCycle(options), session = 'session-1', seq = 0;
  t.after(() => cycle.close());
  const envelope = (record: Record<string, unknown>) => ({ body_id: BODY, session, seq: ++seq, ...record });
  const send = (record: Record<string, unknown>) => cycle.receive(envelope(record));
  const echo = (known = true) => send({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
    clocks: known ? { [CAMERA]: clock.sample() } : { 'other-clock': clock.sample() } });
  const status = (state = 'open', frameReady = true) => send({ iface: 'edge-perception/0.4', kind: 'sensory_status',
    sense: 'camera', state, frame_ready: frameReady, action: null, nonce: null, why: null, t: clock.sample(), clock: CAMERA });
  const frame = (sampleSeq = 1, sourceEpoch = 'camera-epoch'): VisualFrame => ({
    source: 'synthetic', sourceEpoch, sampleSeq, t: clock.sample(), clock: CAMERA, width: 640, height: 480,
  });
  const look = (source: VisualFrame) => {
    cycle.port.commit({ requestId: 'synthetic-look-' + seq, snapshot: cycle.port.capture(),
      action: { kind: 'visual', action: { action: 'LOOK' } }, validateBeforeSend: () => true });
    const command = sent.at(-1); assert(command?.kind === 'look');
    return seen(command, source, clock.sample());
  };
  assert.equal(echo(flags.anchored !== false).outcome, 'ADMITTED');
  assert.equal(status().outcome, 'ADMITTED');
  return { get cycle() { return cycle; }, directory, clock, sent, envelope, send, echo, status, frame, look,
    cold() { cycle.close(); cycle = createPerceptualCycle(options); seq += 20; assert.equal(echo().outcome, 'ADMITTED'); status(); },
    reconnect() { session = 'session-2'; seq = 0; assert.equal(echo().outcome, 'ADMITTED'); status(); },
    rows() {
      cycle.close();
      const journal = PerceptualJournal.open({ instanceDirectory: directory, journalId: 'semantic-boundary', bodyId: BODY });
      try { return journal.recover().records; } finally { journal.close(); }
    },
  };
}
function neuralCounter(f: ReturnType<typeof fixture>, afterVisual?: () => void) {
  let visual = 0, deliveries = 0;
  const owner = bindNativePerceptualAffectContinuous(f.cycle.port, {
    measurementProfile: 'source-sample-v1', visualProfile: 'V12-frame-v1',
    consume(input) {
      deliveries++;
      const count = (input.n2Events ?? []).filter(event => 'groups' in event && event.groups.V12 !== undefined).length;
      visual += count; if (count > 0) afterVisual?.();
    },
    capture() { return null; },
  });
  assert(owner);
  return { get visual() { return visual; }, get deliveries() { return deliveries; } };
}
function assertAbsent(f: ReturnType<typeof fixture>, snapshot = f.cycle.port.capture()) {
  const view = semanticView(snapshot);
  assert.notEqual(view.status, 'current'); assert.equal(view.description, null);
  assert.equal(readNativePerceptualSituation(f.cycle.port, snapshot)?.semanticPresent, false);
}

test('semantic admission requires the exact already committed scene capture, including every frame field', t => {
  const f = fixture(t), frame = f.frame();
  assert.equal(f.send(semantic(frame, 100)).outcome, 'REFUSED');
  assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  const differences: Partial<VisualFrame>[] = [
    { source: 'camera' }, { sourceEpoch: 'different-epoch' }, { sampleSeq: 2 }, { t: 99.9 },
    { clock: 'different-clock' }, { width: 641 }, { height: 481 },
  ];
  for (const difference of differences) {
    assert.equal(f.send(semantic({ ...frame, ...difference }, 100)).outcome, 'REFUSED', JSON.stringify(difference));
    assertAbsent(f);
  }
  assert.equal(f.send(semantic(frame, 100)).outcome, 'ADMITTED');
  const view = semanticView(f.cycle.port.capture());
  assert.equal(view.status, 'current'); assert.equal(view.sceneRelation, 'same_capture');
});

test('async completion keeps capture age and cannot change the native facts of an earlier snapshot', async t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  const before = f.cycle.port.capture(); assertAbsent(f, before);
  let complete!: (record: unknown) => void;
  const pending = new Promise<unknown>(resolve => { complete = resolve; }).then(record => f.cycle.receive(record));
  f.clock.advanceTo(104.9);
  complete(f.envelope(semantic(frame, 104.9, 'Delayed synthetic description.')));
  assert.equal((await pending).outcome, 'ADMITTED');
  const now = f.cycle.port.capture(); assert.equal(semanticView(now).status, 'current');
  ageNear(semanticView(now).capture_age_ms, 4900);
  assert.equal(readNativePerceptualSituation(f.cycle.port, now)?.semanticPresent, true);
  assertAbsent(f, before);
  f.clock.advanceTo(105.01); const expired = f.cycle.port.capture();
  assert.equal(semanticView(expired).status, 'stale'); ageNear(semanticView(expired).capture_age_ms, 5010);
  assertAbsent(f, expired);
});

test('a result first completed beyond the capture TTL never creates a fresh semantic present', t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  f.clock.advanceTo(106); f.send(semantic(frame, 106, 'Completed after original expiry.'));
  assertAbsent(f);
});

for (const changedEpoch of [false, true]) for (const lateStatus of ['described', 'unavailable'] as const)
  test('late old ' + lateStatus + ' cannot replace new capture semantics: ' +
  (changedEpoch ? 'new epoch resets sequence' : 'same epoch'), t => {
  const f = fixture(t), old = f.frame(changedEpoch ? 900 : 1, 'epoch-old');
  assert.equal(f.send(scene(old)).outcome, 'ADMITTED');
  f.clock.advanceTo(101);
  const newer = f.frame(changedEpoch ? 1 : 2, changedEpoch ? 'epoch-new' : 'epoch-old');
  assert.equal(f.send(scene(newer)).outcome, 'ADMITTED');
  f.clock.advanceTo(101.25); assert.equal(f.send(semantic(newer, 101.25, 'NEW capture description.')).outcome, 'ADMITTED');
  f.clock.advanceTo(102);
  const late = semantic(old, 102, 'OLD capture completed later.');
  f.send(lateStatus === 'unavailable' ? { ...late, status: 'unavailable', description: null, why: 'cancelled' } : late);
  const snapshot = f.cycle.port.capture(), view = semanticView(snapshot);
  assert.equal(view.status, 'current'); assert.equal(view.description, 'NEW capture description.');
  // The original 100 s anchor widens by 1 ms for the 101 s source capture (default 1e-3 drift).
  assert.equal(view.sceneRelation, 'same_capture'); ageNear(view.capture_age_ms, 1001);
});

test('fresh semantics for A remain labelled earlier_capture beside scene B without borrowing B age', t => {
  const f = fixture(t), a = f.frame(); assert.equal(f.send(scene(a)).outcome, 'ADMITTED');
  assert.equal(f.send(semantic(a, 100, 'Only capture A was described.')).outcome, 'ADMITTED');
  f.clock.advanceTo(101); assert.equal(f.send(scene(f.frame(2))).outcome, 'ADMITTED');
  f.clock.advanceTo(101.5);
  const snapshot = f.cycle.port.capture(), view = semanticView(snapshot);
  assert.equal(view.status, 'current'); assert.equal(view.description, 'Only capture A was described.');
  assert.equal(view.sceneRelation, 'earlier_capture'); ageNear(view.capture_age_ms, 1500);
  // Scene B keeps its own 1 ms admission uncertainty from the original clock anchor.
  ageNear(parsed(snapshot).now.visual_scene?.image_age_ms ?? null, 501);
  assert.equal(readNativePerceptualSituation(f.cycle.port, snapshot)?.semanticPresent, true);
});

test('LOOK alone is a committed semantic source and completion neither consumes nor refreshes its one-use image', t => {
  const f = fixture(t, { glance: true }), frame = f.frame();
  assert.equal(f.send(f.look(frame)).outcome, 'ADMITTED');
  f.clock.advanceTo(102); assert.equal(f.send(semantic(frame, 102)).outcome, 'ADMITTED');
  const snapshot = f.cycle.port.capture();
  assert.equal(semanticView(snapshot).status, 'current'); ageNear(semanticView(snapshot).capture_age_ms, 2000);
  ageNear(parsed(snapshot).visual?.lastObservation?.imageAgeMs ?? null, 2000);
  assert.equal(takeNativeVisualInput(f.cycle.port, snapshot)?.length, 3);
  assert.equal(takeNativeVisualInput(f.cycle.port, snapshot), null);
  f.clock.advanceTo(106); const stale = f.cycle.port.capture();
  assertAbsent(f, stale); ageNear(parsed(stale).visual?.lastObservation?.imageAgeMs ?? null, 6000);
});

for (const gate of ['eyes_closed', 'frame_not_ready', 'sleep'] as const) test('late completion respects ' + gate + ' and reopening never renews its age', t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  f.clock.advanceTo(101);
  if (gate === 'eyes_closed') f.status('closed');
  else if (gate === 'frame_not_ready') f.status('open', false);
  else f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'synthetic-sleep' } });
  f.send(semantic(frame, 101)); assertAbsent(f);
  f.clock.advanceTo(106);
  if (gate === 'sleep') f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: false, source: 'synthetic-sleep' } });
  else f.status();
  assertAbsent(f);
});

for (const transition of ['reconnect', 'cold'] as const) test(transition + ' cannot reuse historical capture authority for a new semantic result', t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  assert.equal(f.send(semantic(frame, 100)).outcome, 'ADMITTED');
  f.clock.advanceTo(101); f[transition](); assertAbsent(f);
  f.send(semantic(frame, 101, 'Delayed historical capture.')); assertAbsent(f);
  f.send(scene(frame)); f.send(semantic(frame, 101, 'Relabelled replay.')); assertAbsent(f);
  const fresh = f.frame(1, 'fresh-epoch');
  assert.equal(f.send(scene(fresh)).outcome, 'ADMITTED');
  assert.equal(f.send(semantic(fresh, 101, 'Live generation description.')).outcome, 'ADMITTED');
  assert.equal(semanticView(f.cycle.port.capture()).description, 'Live generation description.');
});

test('a late clock anchor cannot reconstruct the unknown age of a previously admitted capture', t => {
  const f = fixture(t, { anchored: false }), frame = f.frame();
  assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  f.clock.advanceTo(101); assert.equal(f.echo().outcome, 'ADMITTED');
  f.send(semantic(frame, 101)); const snapshot = f.cycle.port.capture();
  assertAbsent(f, snapshot); assert.equal(semanticView(snapshot).capture_age_ms, null);
});

test('unavailable and uncertain results are distinct, and only a current description sets semanticPresent', t => {
  const f = fixture(t), first = f.frame(); assert.equal(f.send(scene(first)).outcome, 'ADMITTED');
  assert.equal(f.send({ ...semantic(first, 100), status: 'unavailable', description: null, why: 'inference_failed' }).outcome, 'ADMITTED');
  const missing = f.cycle.port.capture(); assertAbsent(f, missing);
  assert.equal(semanticView(missing).result_status, 'unavailable'); assert.equal(semanticView(missing).description, null);
  f.clock.advanceTo(101); const second = f.frame(2); assert.equal(f.send(scene(second)).outcome, 'ADMITTED');
  assert.equal(f.send(semantic(second, 101, 'Possibly a synthetic cup.', 'uncertain')).outcome, 'ADMITTED');
  const uncertain = f.cycle.port.capture();
  assert.equal(semanticView(uncertain).status, 'current'); assert.equal(semanticView(uncertain).result_status, 'uncertain');
  assert.equal(readNativePerceptualSituation(f.cycle.port, uncertain)?.semanticPresent, true);
});

test('semantic receipts produce no extra neural delivery, automatic N call, action or memory/dialogue entry', async t => {
  const f = fixture(t), n = neuralCounter(f), frame = f.frame(); let calls = 0;
  const driver = createPerceptualDriver({ perception: f.cycle, observationVersion: 'V2',
    host: { async considerCognitive() { calls++; throw Error('UNEXPECTED_HOST'); } },
    select() { throw Error('UNEXPECTED_SELECTION'); }, close() {} });
  t.after(() => driver.close());
  assert.equal(f.send(scene(frame, 100, features(frame))).outcome, 'ADMITTED');
  assert.equal(n.visual, 1); const deliveries = n.deliveries;
  const result = driver.receive(f.envelope(semantic(frame, 100)));
  assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, null);
  await driver.idle();
  assert.equal(calls, 0); assert.equal(n.visual, 1); assert.equal(n.deliveries, deliveries); assert.equal(f.sent.length, 0);
  assert.equal(readPerceptualMemoryInput(f.cycle, 0), null);
  assert.equal(readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).turns.length, 0);
});

test('post-COMMIT observer reentry can describe the committed source without a second neural callback', t => {
  const f = fixture(t), frame = f.frame(); let entered = 0;
  const n = neuralCounter(f, () => {
    entered++;
    assert.equal(f.send(semantic(frame, 100, 'Description during original observer reentry.')).outcome, 'ADMITTED');
    assert.equal(semanticView(f.cycle.port.capture()).description, 'Description during original observer reentry.');
  });
  assert.equal(f.send(scene(frame, 100, features(frame))).outcome, 'ADMITTED');
  assert.equal(entered, 1); assert.equal(n.visual, 1);
  assert.equal(semanticView(f.cycle.port.capture()).description, 'Description during original observer reentry.');
});

test('failed original COMMIT fences live perception and rolls back the semantic journal entry', t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  const n = neuralCounter(f), exec = DatabaseSync.prototype.exec;
  const mock = t.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    if (sql === 'COMMIT') throw Error('synthetic-before-commit');
    return exec.call(this, sql);
  });
  try {
    const result = f.send(semantic(frame, 100, 'ROLLBACK_SEMANTIC_SHOULD_NOT_COMMIT'));
    assert.equal(result.outcome, 'REFUSED'); assert.equal(result.code, 'COMMIT_UNKNOWN');
  } finally { mock.mock.restore(); }
  assert.throws(() => f.cycle.port.capture(), /PERCEPTUAL_CLOSED/);
  assert.equal(n.deliveries, 0); f.cold(); assertAbsent(f);
  assert.equal(f.rows().some(row => JSON.stringify(row.value).includes('ROLLBACK_SEMANTIC_SHOULD_NOT_COMMIT')), false);
});

for (const mode of ['commit-then-throw', 'post-commit-file-check'] as const) test(mode + ' preserves UNKNOWN fencing and never cold-replays semantic present', t => {
  const f = fixture(t), frame = f.frame(); assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  const n = neuralCounter(f), exec = DatabaseSync.prototype.exec, prepare = DatabaseSync.prototype.prepare;
  let committed = false;
  const execMock = t.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    const result = exec.call(this, sql);
    if (sql === 'COMMIT') { committed = true; if (mode === 'commit-then-throw') throw Error('synthetic-after-commit'); }
    return result;
  });
  const prepareMock = t.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
    const statement = prepare.call(this, sql);
    if (committed && mode === 'post-commit-file-check' && sql === 'PRAGMA page_count')
      t.mock.method(statement, 'get', () => ({ page_count: 0 }));
    return statement;
  });
  const packet = f.envelope(semantic(frame, 100));
  try {
    const result = f.cycle.receive(packet);
    assert.equal(result.outcome, 'REFUSED'); assert.equal(result.code, 'COMMIT_UNKNOWN');
    assert.throws(() => f.cycle.port.capture()); assert.equal(n.visual, 0); assert.equal(n.deliveries, 0);
  } finally { execMock.mock.restore(); prepareMock.mock.restore(); }
  f.cold(); assertAbsent(f);
  assert.equal(f.cycle.receive(packet).outcome, 'DUPLICATE'); assertAbsent(f);
});

test('without semantic opt-in the original snapshot/native shape stays absent and the new wire is refused', t => {
  const f = fixture(t, { enabled: false }), frame = f.frame();
  assert.equal(f.send(scene(frame)).outcome, 'ADMITTED');
  assert.equal(f.send(semantic(frame, 100)).outcome, 'REFUSED');
  const snapshot = f.cycle.port.capture(), native = readNativePerceptualSituation(f.cycle.port, snapshot);
  assert.equal(Object.hasOwn(parsed(snapshot).now, 'visual_semantics'), false);
  assert(native); assert.equal(Object.hasOwn(native, 'semanticPresent'), false);
});


const SEMANTIC_SIGHT = 'eyes open; this moment carries a model description of an earlier capture, with its age and relation to the latest scene; no picture is attached';
const IMAGE_SIGHT = 'eyes open; this moment carries one panorama and its focused detail from the same captured view';
for (const images of [false, true]) test('actual CP1 consumes semanticPresent in the native request' +
  (images ? ' with attached images taking priority' : ' without enabling an image service'), async t => {
  const root = mkdtempSync(join(tmpdir(), 'semantic-native-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory); writeFileSync(join(root, 'INDEX.md'), 'Synthetic native CP1 semantic request; counter and HTTP are mocked.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const config: Cp1LocalBindingsConfig = {
    ...base, vault: { ...base.vault, maxCalls: 120, callBudgetProfile: 'cp1-30m-120-v1', storageProfile: 'blocks-br4-safety-br4-v1' },
    limits: { total: 120, hourly: 120, daily: 120 },
    perception: { journalId: base.perception.journalId, body: base.perception.body,
      eyes: { clock: CAMERA, motion_threshold: { value: .15, source: 'synthetic' } },
      visualScene: sceneConfig, visualSemantic: semanticConfig,
      ...(images ? { visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } } : {}) },
    situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    http: { ...base.http, ...(images ? { imageInputProfile: 'nemotron-look-pair-v2' as const } : {}) },
    tokenizer: { ...base.tokenizer, ...(images ? { imageTokenization: {
      endpoint: 'https://synthetic.invalid/tokenize', model: base.http.model, maxModelLen: 16384 as const, timeoutMs: 1000,
    } } : {}) },
  };
  const requests: { messages: { role: string; content: unknown }[] }[] = [], workers: WorkerOptions[] = [], sent: EffectorCommand[] = [];
  class Counter extends EventEmitter {
    readonly control: Int32Array;
    constructor(options: WorkerOptions) { super(); workers.push(options); this.control = new Int32Array(options.workerData.control); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); assert.equal(typeof message.id, 'number');
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const mocked = t.mock.method(workerThreads, 'Worker', function(_file: string | URL, options?: WorkerOptions) {
    assert(options); return new Counter(options);
  });
  syncBuiltinESMExports();
  const previousFetch = globalThis.fetch;
  globalThis.fetch = async (_input, init) => {
    assert(typeof init?.body === 'string'); requests.push(JSON.parse(init.body));
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant',
      content: JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SILENT' ? 4 : -4])), payloads: {} }),
    } }] }), { headers: { 'content-type': 'application/json' } });
  };
  t.after(() => { globalThis.fetch = previousFetch; mocked.mock.restore(); syncBuiltinESMExports(); });
  const live = createCp1LocalBindings(config, { send(command) { sent.push(command); return 'handed_over'; } });
  try {
    let seq = 0;
    const receive = (record: Record<string, unknown>) => live.perception.receive({ body_id: BODY, session: 'synthetic-native', seq: ++seq, ...record });
    assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: live.perception.probe().nonce, clocks: { [CAMERA]: 100 } }).outcome, 'ADMITTED');
    assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open', frame_ready: true,
      action: null, nonce: null, why: null, t: 100, clock: CAMERA }).outcome, 'ADMITTED');
    const frame: VisualFrame = { source: 'synthetic', sourceEpoch: 'native-epoch', sampleSeq: 1, t: 100, clock: CAMERA, width: 640, height: 480 };
    assert.equal(receive(scene(frame)).outcome, 'ADMITTED');
    if (images) {
      live.perception.port.commit({ requestId: 'synthetic-native-look', snapshot: live.perception.port.capture(),
        action: { kind: 'visual', action: { action: 'LOOK' } }, validateBeforeSend: () => true });
      const command = sent.at(-1); assert(command?.kind === 'look');
      assert.equal(receive(seen(command, frame, 100)).outcome, 'ADMITTED');
    }
    assert.equal(receive(semantic(frame, 100, 'Synthetic description reaches the original cognitive request.')).outcome, 'ADMITTED');
    const snapshot = live.perception.port.capture();
    assert.equal(readNativePerceptualSituation(live.perception.port, snapshot)?.semanticPresent, true);
    assert.equal(requests.length, 0);
    const result = await live.host.considerCognitive({ requestId: 'synthetic-native-read', selection: live.select() });
    assert.equal(result.kind, 'SELECTED'); assert.equal(requests.length, 1);
    const text = JSON.stringify(requests[0]);
    assert(text.includes('Synthetic description reaches the original cognitive request.'));
    assert(text.includes(images ? IMAGE_SIGHT : SEMANTIC_SIGHT));
    assert(!text.includes('nothing they see reaches you yet'));
    if (images) assert(!text.includes(SEMANTIC_SIGHT));
    assert.equal(requests[0]!.messages.some(message => Array.isArray(message.content)), images);
    assert.equal(workers.length, 1);
    assert.equal(workers[0]?.workerData.config.tokenization !== undefined, images);
  } finally { await live.close(); }
});
