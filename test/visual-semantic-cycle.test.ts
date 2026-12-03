import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualSituation, readNativeVisualSituation,
  readPerceptualDialogue, readPerceptualMemoryInput, bindNativePerceptualAffectContinuous } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { PerceptualStream, RecordStore } from '../src/perceptual-journal.ts';
import type { EventEntry } from '../src/percept-history.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, startLiveNetworkN2, readLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { nativeEventForN2 } from '../src/affect-feature-input.ts';

const B = 'synthetic-body', C = 'synthetic-camera';
const binding = { modelManifestSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64), promptSha256: 'c'.repeat(64) };
const semantic = { version: 'visual-semantic/1' as const, maxAgeMs: 5000, binding };
type View = { now: { visual_semantics?: { status: string; why: string | null; capture_age_ms: number | null;
  result_status: string | null; description: string | null; sceneRelation: string } }; visual?: { notice: string; lastObservation: { imageAgeMs: number | null } | null } };
const parse = (text: string) => JSON.parse(text) as View;
function jpeg(w = 384, h = 216) { return 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
  255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64'); }
function fixture(t: TestContext, options: { anchored?: boolean; semantic?: boolean; glance?: boolean } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'visual-semantic-')), clock = createManualLiveChoiceClock(100), sent: EffectorCommand[] = [];
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic original clock/journal/driver/n2; no media, VLM or external model.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const config: PerceptualCycleOptions = { instanceDirectory: root, journalId: 'semantic-journal', body: { body_id: B, label: 'Synthetic' },
    clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2', affectNetwork: 'n2',
    eyes: { clock: C, motion_threshold: { value: .15, source: 'synthetic' } },
    visualScene: { version: 'visual-scene/1', maxAgeMs: 5000, detector: null },
    ...(options.semantic === false ? {} : { visualSemantic: semantic }),
    ...(options.glance ? { visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } } : {}),
    send(command) { sent.push(command); return 'handed_over'; } };
  let cycle = createPerceptualCycle(config), session = 'session-1', seq = 0;
  t.after(() => cycle.close());
  const send = (record: Record<string, unknown>) => cycle.receive({ body_id: B, session, seq: ++seq, ...record });
  const echo = (known = true) => send({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
    clocks: known ? { [C]: clock.sample() } : { other: clock.sample() } });
  const status = (state = 'open') => send({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state, frame_ready: true,
    action: null, nonce: null, why: null, t: clock.sample(), clock: C });
  function scene(sampleSeq = 1, epoch = 'camera-epoch') { return { iface: 'visual-scene/1', kind: 'scene_snapshot', status: 'observed', why: null,
    t: clock.sample(), clock: C, frame: { source: 'synthetic', sourceEpoch: epoch, sampleSeq, t: clock.sample(), clock: C, width: 640, height: 480 },
    features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: epoch, sampleSeq,
      values: [.8,0,.2,0,.5,.3,.1,-.5,.5,0,0,0], known: [true,false,true,false,true,true,true,true,true,false,false,false] },
    lightReference: null, objects: null }; }
  const describe = (source: ReturnType<typeof scene>, description = 'A cup may be beside a book.') => ({ iface: 'visual-semantic/1',
    kind: 'visual_semantic', frame: source.frame, t: clock.sample(), clock: C, binding,
    status: 'described', description, why: null });
  const f = { root, clock, sent, scene, describe, send, echo, status, get cycle() { return cycle; },
    view() { return parse(cycle.port.capture().text); },
    look(source = scene()) {
      cycle.port.commit({ requestId: 'look-' + seq, snapshot: cycle.port.capture(), action: { kind: 'visual', action: { action: 'LOOK' } }, validateBeforeSend: () => true });
      const command = sent.at(-1) as VisualCommand, gaze = command.gaze, crop = visualCrop(640, 480, gaze);
      return { iface: 'visual-glance/2', kind: 'look_result', action: command.action, nonce: command.nonce, status: 'seen', why: null,
        t: clock.sample(), clock: C, gaze, frame: source.frame, crop, lightReference: null,
        features: { ...source.features, values: [...source.features.values.slice(0,9),2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
          known: [...source.features.known.slice(0,9),true,true,true] },
        images: [{type:'image_url',image_url:{url:jpeg()}},{type:'image_url',image_url:{url:jpeg(448,448)}}] };
    },
    nextSession() { session = 'session-2'; seq = 0; assert.equal(echo().outcome, 'ADMITTED'); assert.equal(status().outcome, 'ADMITTED'); },
    cold() { cycle.close(); cycle = createPerceptualCycle(config); seq += 20; assert.equal(echo().outcome, 'ADMITTED'); assert.equal(status().outcome, 'ADMITTED'); },
    rows() { cycle.close(); const j = PerceptualJournal.open({ instanceDirectory: root, journalId: 'semantic-journal', bodyId: B });
      try { return j.recover().records; } finally { j.close(); } },
  };
  assert.equal(echo(options.anchored !== false).outcome, 'ADMITTED'); assert.equal(status().outcome, 'ADMITTED'); return f;
}
function neural(f: ReturnType<typeof fixture>, after?: () => void) {
  const shape = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, visualProfile: 'V12-frame-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, row) => n + row.length, 0));
  for (const row of layout) for (let i=0;i<row.length;i++) bytes.writeFloatLE(row.name.endsWith('.tauMs') ? 60000
    : row.name === 'groups.V12.weight' && i === 0 || row.name === 'layers.0.weight_ih' && i >= 4 ? 1 : 0, 4*(row.offset+i));
  const sha = createHash('sha256').update(bytes).digest('hex');
  const weights = loadLiveNetworkN2({ format: 'affect-live-n2', ...shape, measurementProfile: 'source-sample-v1', weightsSha256: sha,
    e64Binding: null, sourceVersions: { native19:'native', B12:'b', D6:'d', E64:'disabled', V12:'edge-visual-features/1' } }, bytes, sha);
  let state = startLiveNetworkN2(weights, f.clock.sample()*1000), count = 0;
  const bound = bindNativePerceptualAffectContinuous(f.cycle.port, { measurementProfile: 'source-sample-v1', visualProfile: 'V12-frame-v1',
    consume(input) { const events = (input.n2Events ?? []).map(e => 'arrivalMs' in e ? e : nativeEventForN2(e));
      count += events.filter(e => e.groups.V12 !== undefined).length;
      state = readLiveNetworkN2(weights, state, input.asOfMs, events).session; after?.(); },
    capture(at) { return state = readLiveNetworkN2(weights, state, at, []).session; } });
  assert(bound); return { bound, get count() { return count; }, get state() { return state; } };
}

test('semantic records commit to existing events and the next context without N, dialogue, memory or another V12', async t => {
  const f = fixture(t), n = neural(f), source = f.scene(); f.send(source); assert.equal(n.count, 1); assert(n.state.hidden[0]![0]! > 0);
  let calls = 0;
  const driver = createPerceptualDriver({ perception: f.cycle, observationVersion: 'V2',
    host: { async considerCognitive() { calls++; throw Error('UNEXPECTED_HOST'); } }, select() { throw Error('UNEXPECTED_SELECTION'); }, close() {} });
  t.after(() => driver.close()); f.clock.advanceTo(102);
  const result = driver.receive({ body_id: B, session: 'session-1', seq: 100, ...f.describe(source) });
  assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, null); await driver.idle(); assert.equal(calls, 0); assert.equal(n.count, 1);
  const snapshot = f.cycle.port.capture(), view = parse(snapshot.text).now.visual_semantics!;
  assert.equal(view.status, 'current'); assert.equal(view.description, 'A cup may be beside a book.'); assert(view.capture_age_ms! >= 2000);
  assert.equal(view.sceneRelation, 'same_capture'); assert.equal(readNativePerceptualSituation(f.cycle.port, snapshot)?.semanticPresent, true);
  assert.equal(readNativeVisualSituation(f.cycle.port, snapshot), null); assert.equal(readPerceptualMemoryInput(f.cycle, 0), null);
  assert.equal(readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).turns.length, 0);
  assert.equal(f.sent.length, 0); assert(!snapshot.text.includes('camera-epoch'));
  const rows = f.rows().filter(row => row.stream === 'events').map(row => row.value as EventEntry);
  const sourceRow = rows.find(row => row.event === 'visual_scene'), semanticRow = rows.find(row => row.event === 'visual_semantic');
  assert(sourceRow?.event === 'visual_scene' && semanticRow?.event === 'visual_semantic');
  assert.deepEqual(semanticRow.captureRef, sourceRow.ref); assert.deepEqual(semanticRow.record.frame, sourceRow.record.frame);
});
test('a late A remains A while panorama B is current, and late completion cannot replace newer B semantics', t => {
  const f = fixture(t), a = f.scene(1); f.send(a); f.clock.advanceTo(101); const b = f.scene(2); f.send(b);
  f.clock.advanceTo(102); assert.equal(f.send(f.describe(a, 'estimate A')).outcome, 'ADMITTED');
  const frozen = f.cycle.port.capture(), view = parse(frozen.text).now.visual_semantics!;
  assert.equal(view.description, 'estimate A'); assert.equal(view.sceneRelation, 'earlier_capture'); assert(view.capture_age_ms! >= 2000);
  assert.equal(f.send(f.describe(b, 'estimate B')).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.description, 'estimate B'); assert.equal(parse(frozen.text).now.visual_semantics?.description, 'estimate A');
  assert.equal(f.send(f.describe(a, 'estimate A')).outcome, 'DUPLICATE');
  assert.equal(f.send(f.describe(a, 'changed A')).code, 'VISUAL_SEMANTIC_CAPTURE_CONFLICT');
  assert.equal(f.view().now.visual_semantics?.description, 'estimate B');
});
test('old-epoch completion cannot overwrite the semantics of the actual new capture source', t => {
  const f = fixture(t), a = f.scene(999, 'old-epoch'); f.send(a); f.clock.advanceTo(101);
  const b = f.scene(1, 'new-epoch'); f.send(b); f.send(f.describe(b, 'new epoch'));
  assert.equal(f.send(f.describe(a, 'old epoch')).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.description, 'new epoch');
});
test('a new camera epoch at equal monotonic time uses its actual scene binding rather than globally comparing sequence numbers', t => {
  const f = fixture(t), a = f.scene(999, 'old-epoch'); f.send(a); f.send(f.describe(a, 'old'));
  const b = f.scene(1, 'new-epoch'); assert.equal(f.send(b).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.status, 'unknown'); assert.equal(f.view().now.visual_semantics?.description, null);
  assert.equal(f.send(f.describe(b, 'new')).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.status, 'current'); assert.equal(f.view().now.visual_semantics?.description, 'new');
});
test('an unknown original camera age cannot be repaired by an anchor at semantic completion', t => {
  const f = fixture(t, { anchored: false }), a = f.scene(); f.send(a); f.clock.advanceTo(101); f.echo();
  assert.equal(f.send(f.describe(a)).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.status, 'unknown'); assert.equal(f.view().now.visual_semantics?.capture_age_ms, null);
  assert.equal(f.view().now.visual_semantics?.description, null);
});
test('stale, reconnect, cold and closed eyes never refresh an existing semantic capture', t => {
  const f = fixture(t), a = f.scene(); f.send(a); f.send(f.describe(a));
  f.status('closed'); assert.equal(f.view().now.visual_semantics?.status, 'unknown');
  f.clock.advanceTo(106); f.status('open'); assert.equal(f.view().now.visual_semantics?.status, 'stale');
  assert.equal(f.send({ ...f.describe(a), t: 106 }).outcome, 'DUPLICATE');
  assert.equal(f.view().now.visual_semantics?.description, null); f.nextSession();
  assert.equal(f.view().now.visual_semantics?.capture_age_ms, null); f.cold();
  assert.equal(f.view().now.visual_semantics?.status, 'unknown');
  const fresh = f.scene(1, 'fresh-epoch'); f.send(fresh); f.send(f.describe(fresh, 'fresh'));
  assert.equal(f.view().now.visual_semantics?.description, 'fresh');
});
test('evicted capture provenance remains unknown instead of inventing a completion-time origin', t => {
  const f = fixture(t), first = f.scene(1); f.send(first);
  for (let i=2;i<=257;i++) { f.clock.advanceTo(100+i/100); f.send(f.scene(i)); }
  assert.equal(f.send(f.describe(first)).outcome, 'ADMITTED');
  assert.equal(f.view().now.visual_semantics?.status, 'unknown'); assert.equal(f.view().now.visual_semantics?.capture_age_ms, null);
});
test('scene without features still leaves the first real LOOK neural sample available; semantics does not refresh LOOK age', t => {
  const f = fixture(t, { glance: true }), n = neural(f), a = f.scene(); f.send({ ...a, features: null });
  f.clock.advanceTo(101); f.send(f.describe(a)); assert.equal(n.count, 0);
  assert.equal(f.send(f.look(a)).outcome, 'ADMITTED'); assert.equal(n.count, 1);
  const before = f.view().visual?.lastObservation?.imageAgeMs; f.clock.advanceTo(102);
  const b = f.scene(2); f.send(b); f.send(f.describe(b, 'newer description'));
  const view = f.view(); assert(view.visual?.lastObservation?.imageAgeMs! >= before! + 1000);
  assert.equal(view.now.visual_semantics?.sceneRelation, 'same_capture'); assert.match(view.visual!.notice, /description/);
});
test('unknown frame, changed immutable frame, binding or clock is refused without a current description', t => {
  const f = fixture(t), a = f.scene(); assert.equal(f.send(f.describe(a)).code, 'VISUAL_SEMANTIC_CAPTURE_REQUIRED'); f.send(a);
  assert.equal(f.send({ ...f.describe(a), frame: { ...a.frame, t: 99 } }).code, 'VISUAL_CAPTURE_CONFLICT');
  assert.equal(f.send({ ...f.describe(a), binding: { ...binding, promptSha256: 'd'.repeat(64) } }).code, 'VISUAL_SEMANTIC_BINDING');
  assert.equal(f.send({ ...f.describe(a), clock: 'other' }).code, 'VISUAL_SEMANTIC_TIME');
  assert.equal(f.view().now.visual_semantics?.description, null);
});
test('uncertain and unavailable are preserved without turning unknown objects into zero detections', t => {
  const f = fixture(t), a = f.scene(); f.send(a); f.send({ ...f.describe(a), status: 'uncertain' });
  assert.equal(f.view().now.visual_semantics?.result_status, 'uncertain');
  f.clock.advanceTo(101); const b = f.scene(2); f.send(b); f.send({ ...f.describe(b), status: 'unavailable', description: null, why: 'timeout' });
  assert.equal(f.view().now.visual_semantics?.status, 'unavailable'); assert.equal(f.view().now.visual_semantics?.why, 'timeout');
  assert.equal(f.view().now.visual_semantics?.description, null);
  assert.equal(JSON.parse(f.cycle.port.capture().text).now.visual_scene.detections, null);
});
for (const mode of ['before-commit', 'commit-then-throw', 'post-commit-file-check'] as const)
  test(`${mode} publishes neither semantic RAM nor a usable situation`, t => {
    const f = fixture(t), a = f.scene(); f.send(a);
    const exec = DatabaseSync.prototype.exec, prepare = DatabaseSync.prototype.prepare; let committed = false;
    const e = t.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
      if (sql === 'COMMIT' && mode === 'before-commit') throw Error('synthetic-before-commit');
      const value = exec.call(this, sql); if (sql === 'COMMIT') { committed = true; if (mode === 'commit-then-throw') throw Error('synthetic-after-commit'); } return value; });
    const p = t.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
      const statement = prepare.call(this, sql); if (committed && mode === 'post-commit-file-check' && sql === 'PRAGMA page_count')
        t.mock.method(statement, 'get', () => ({ page_count: 0 })); return statement; });
    assert.equal(f.send(f.describe(a)).outcome, 'REFUSED'); assert.throws(() => f.cycle.port.capture());
    e.mock.restore(); p.mock.restore(); f.cold();
    assert.equal(f.view().now.visual_semantics?.status, 'unknown'); assert.equal(f.view().now.visual_semantics?.description, null);
  });
test('semantic-only input does not invoke a neural observer; later observer reentry cannot roll back semantics', t => {
  const f = fixture(t); let armed = false, entered = false; const observed: (string | null | undefined)[] = [];
  neural(f, () => { if (!armed) return; observed.push(f.view().now.visual_semantics?.description);
    if (!entered) { entered = true; f.clock.advanceTo(101); const b = f.scene(4); f.send(b); f.send(f.describe(b, 'B')); } });
  const a = f.scene(1); f.send(a); armed = true; f.send(f.describe(a, 'A'));
  // A semantic-only receive does not itself create a neural event/observer callback.
  assert.equal(observed.length, 0); assert.equal(f.view().now.visual_semantics?.description, 'A');
  f.clock.advanceTo(100.5); f.send(f.scene(3));
  assert.equal(observed[0], 'A'); assert.equal(f.view().now.visual_semantics?.description, 'B');
});
test('warm semantic receives avoid full event scans, while the unconfigured path keeps its old shape', t => {
  let scans = 0; const original = PerceptualJournal.prototype.stream;
  t.mock.method(PerceptualJournal.prototype, 'stream', function<T>(this: PerceptualJournal, name: PerceptualStream): RecordStore<T> {
    const store = original.call(this, name) as RecordStore<T>; return Object.freeze({ ...store, all() { scans++; return store.all(); } }); });
  const f = fixture(t, { glance: true }), a = f.scene(); f.send(a); scans = 0;
  assert.equal(f.send(f.describe(a)).outcome, 'ADMITTED'); assert.equal(scans, 0);
  const off = fixture(t, { semantic: false }), b = off.scene(); off.send(b);
  assert.equal(off.send(off.describe(b)).code, 'VISUAL_SEMANTIC_NOT_CONFIGURED');
  const snapshot = off.cycle.port.capture(); assert.equal(Object.hasOwn(parse(snapshot.text).now, 'visual_semantics'), false);
  assert.equal(Object.hasOwn(readNativePerceptualSituation(off.cycle.port, snapshot)!, 'semanticPresent'), false);
});
